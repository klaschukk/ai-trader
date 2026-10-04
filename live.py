"""Real-money mirror of one paper bot through ccxt.  OFF unless .env turns it on.

The paper bot stays the source of truth; this module copies its position state to a real
exchange account every tick:
  paper just entered  -> market buy (capped at LIVE_MAX_EUR) + stop-loss order ON the exchange
  paper flat, live in -> cancel stop, market sell everything
  stop filled on the exchange while paper still holds -> stay out (never chase an old entry)

Safety:
  - no stop on the exchange = no position: if the stop can't be placed we sell immediately
  - kill switch: account equity below start * (1 - LIVE_KILL_DRAWDOWN) -> sell all, disable
  - file STOP in the project dir -> no new buys (open position keeps its exchange stop)
  - `trader.py live panic` -> cancel everything, sell everything, disable
  - the account should hold only the bot's money (equity and the kill switch use the whole account)

CLI: trader.py live check | status | panic | reset
"""
import json
import math
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".env"
STOP_FILE = ROOT / "STOP"

DEFAULTS = {
    "LIVE_ENABLED": "0",
    "LIVE_EXCHANGE": "myokx",        # ccxt id: myokx (OKX for EEA), bybiteu, kraken, bitvavo
    "LIVE_SANDBOX": "1",             # 1 = exchange demo/testnet, 0 = real money
    "LIVE_FOLLOW": "sonnet",         # paper bot to mirror
    "LIVE_SYMBOL": "BTC/EUR",
    "LIVE_MAX_EUR": "20",
    "LIVE_KILL_DRAWDOWN": "0.20",
    "LIVE_DEFAULT_STOP_PCT": "1.5",
    "LIVE_API_KEY": "",
    "LIVE_API_SECRET": "",
    "LIVE_API_PASSWORD": "",         # OKX passphrase
}


def load_env(path=ENV):
    cfg = dict(DEFAULTS)
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                cfg[k.strip()] = v.split("#")[0].strip().strip('"').strip("'")
    return cfg


def make_exchange(cfg):
    import ccxt
    ex = getattr(ccxt, cfg["LIVE_EXCHANGE"])({
        "apiKey": cfg["LIVE_API_KEY"], "secret": cfg["LIVE_API_SECRET"],
        "password": cfg["LIVE_API_PASSWORD"] or None, "enableRateLimit": True,
        "options": {"defaultType": "spot"},
    })
    if cfg["LIVE_SANDBOX"] == "1":
        ex.set_sandbox_mode(True)
    return ex


class Live:
    def __init__(self, con, cfg=None, exchange=None):
        self.con, self.cfg = con, cfg or load_env()
        self.symbol = self.cfg["LIVE_SYMBOL"]
        self.base, self.quote = self.symbol.split("/")
        self.max_eur = float(self.cfg["LIVE_MAX_EUR"])
        self.kill = float(self.cfg["LIVE_KILL_DRAWDOWN"])
        self._ex = exchange
        con.executescript("""
        CREATE TABLE IF NOT EXISTS live_state(k TEXT PRIMARY KEY, v TEXT);
        CREATE TABLE IF NOT EXISTS live_events(id INTEGER PRIMARY KEY, ts INTEGER, kind TEXT, amount REAL,
            price REAL, cost REAL, fee REAL, order_id TEXT, paper_price REAL, note TEXT);
        """)

    # ------------------------------------------------------------ plumbing

    @property
    def ex(self):
        if self._ex is None:
            self._ex = make_exchange(self.cfg)
        return self._ex

    @property
    def mode(self):
        return "DEMO" if self.cfg["LIVE_SANDBOX"] == "1" else "REAL"

    def get(self, k, default=None):
        row = self.con.execute("SELECT v FROM live_state WHERE k=?", (k,)).fetchone()
        return json.loads(row[0]) if row else default

    def put(self, k, v):
        self.con.execute("INSERT OR REPLACE INTO live_state VALUES(?,?)", (k, json.dumps(v)))
        self.con.commit()

    def event(self, kind, amount=0, price=0, cost=0, fee=0, order_id="", paper_price=0, note=""):
        self.con.execute("INSERT INTO live_events(ts,kind,amount,price,cost,fee,order_id,paper_price,note) "
                         "VALUES(?,?,?,?,?,?,?,?,?)", (int(time.time()), kind, amount, price, cost, fee,
                                                       str(order_id or ""), paper_price, note))
        self.con.commit()

    def balances(self):
        b = self.ex.fetch_balance()
        total, free = b.get("total") or {}, b.get("free") or {}
        return (float(total.get(self.base) or 0), float(free.get(self.base) or 0),
                float(total.get(self.quote) or 0), float(free.get(self.quote) or 0))

    def prices(self):
        t = self.ex.fetch_ticker(self.symbol)
        last = float(t.get("last") or 0)
        return float(t.get("bid") or last), float(t.get("ask") or last)

    def min_cost(self, ask):
        lim = self.ex.market(self.symbol)["limits"]
        by_cost = (lim.get("cost") or {}).get("min") or 0
        by_amount = ((lim.get("amount") or {}).get("min") or 0) * ask
        return max(by_cost, by_amount, 1.0) * 1.03   # small buffer for price moves and rounding

    def floor_amount(self, amount):
        return float(self.ex.amount_to_precision(self.symbol, amount))

    def wait_fill(self, order):
        """Market orders fill instantly, but some exchanges report it a moment later."""
        oid = order.get("id")
        for _ in range(6):
            if order.get("filled") and order.get("status") in ("closed", None) and order.get("average"):
                break
            time.sleep(0.5)
            order = self.ex.fetch_order(oid, self.symbol)
        fee = order.get("fee") or {}
        fee_cost = float(fee.get("cost") or 0)
        if fee.get("currency") == self.base:          # fee taken in BTC -> value it in EUR
            fee_cost *= float(order.get("average") or 0)
        return order, fee_cost

    # ------------------------------------------------------------ orders

    def open_orders(self):
        orders = []
        for params in ({}, {"trigger": True}):
            try:
                orders += self.ex.fetch_open_orders(self.symbol, None, None, params)
            except Exception:
                pass
        seen, out = set(), []
        for o in orders:
            if o["id"] not in seen:
                seen.add(o["id"])
                out.append(o)
        return out

    def cancel_all(self):
        for o in self.open_orders():
            for params in ({"trigger": True}, {}):
                try:
                    self.ex.cancel_order(o["id"], self.symbol, params)
                    self.event("cancel", order_id=o["id"], note=o.get("type") or "")
                    break
                except Exception:
                    continue
        self.put("stop_id", None)

    def market_sell_all(self, paper_price, note):
        _, free_base, _, _ = self.balances()
        bid, _ = self.prices()
        amount = self.floor_amount(free_base)
        if amount * bid < self.min_cost(bid) / 1.03:
            if amount > 0:
                self.event("dust", amount=amount, price=bid, note="below exchange minimum, left in account")
            return None
        order, fee = self.wait_fill(self.ex.create_order(self.symbol, "market", "sell", amount))
        self.event("sell", amount=float(order.get("filled") or amount), price=float(order.get("average") or bid),
                   cost=float(order.get("cost") or 0), fee=fee, order_id=order.get("id"),
                   paper_price=paper_price, note=note)
        return order

    def buy(self, budget, stop_pct, paper_price, note):
        _, ask = self.prices()
        if self.ex.has.get("createMarketBuyOrderWithCost"):
            order = self.ex.create_market_buy_order_with_cost(self.symbol, budget)
        else:
            order = self.ex.create_order(self.symbol, "market", "buy", self.floor_amount(budget / ask))
        order, fee = self.wait_fill(order)
        avg = float(order.get("average") or ask)
        self.event("buy", amount=float(order.get("filled") or 0), price=avg, cost=float(order.get("cost") or budget),
                   fee=fee, order_id=order.get("id"), paper_price=paper_price, note=note)

        _, free_base, _, _ = self.balances()
        amount = self.floor_amount(free_base)
        stop_price = float(self.ex.price_to_precision(self.symbol, avg * (1 - stop_pct / 100)))
        try:
            stop = self.ex.create_order(self.symbol, "market", "sell", amount, None, {"stopLossPrice": stop_price})
            self.put("stop_id", stop.get("id"))
            self.event("stop-placed", amount=amount, price=stop_price, order_id=stop.get("id"),
                       note=f"-{stop_pct:g}% from {avg:.2f}")
        except Exception as e:
            # rule: never sit in a position without a stop on the exchange
            self.event("error", note=f"stop not placed ({type(e).__name__}: {str(e)[:150]}), closing position")
            self.market_sell_all(paper_price, "no exchange stop -> closed")

    def panic(self, reason):
        self.cancel_all()
        self.market_sell_all(0, reason)
        self.put("disabled", reason)
        self.event("disabled", note=reason)

    # ------------------------------------------------------------ the tick

    def sync(self, paper, decision, paper_price, now):
        """Mirror the paper bot's position.  Returns a one-line status for the tick log."""
        if self.cfg["LIVE_ENABLED"] != "1":
            return "off"
        if not self.cfg["LIVE_API_KEY"] or not self.cfg["LIVE_API_SECRET"]:
            return "enabled but no API keys in .env"
        if self.get("disabled"):
            return f"disabled: {self.get('disabled')} (trader.py live reset)"

        self.ex.load_markets()
        bid, ask = self.prices()
        base_total, _, quote_total, quote_free = self.balances()
        equity = base_total * bid + quote_total
        start = self.get("start_equity")
        if start is None:
            start = equity
            self.put("start_equity", start)
            self.event("start", price=bid, cost=equity, note=f"{self.mode} {self.cfg['LIVE_EXCHANGE']}")
        self.put("last", {"ts": now, "equity": equity, "base": base_total, "quote": quote_total, "bid": bid,
                          "mode": self.mode, "exchange": self.cfg["LIVE_EXCHANGE"], "start": start})

        if equity < start * (1 - self.kill):
            self.panic(f"kill switch: equity {equity:.2f} < {start * (1 - self.kill):.2f}")
            return f"KILL SWITCH at {equity:.2f} {self.quote}"

        dust = self.min_cost(bid) / 1.03
        live_in = base_total * bid >= dust
        paper_in = paper["qty"] > 0
        was_in = self.get("in_position", False)

        if was_in and not live_in:
            self.event("closed-on-exchange", price=bid, paper_price=paper_price, note="stop filled on exchange")
            self.put("stop_id", None)

        status = "flat"
        if paper_in and not live_in:
            if paper["entry_ts"] != now:
                status = "paper holds an older entry, not chasing"
            elif STOP_FILE.exists():
                self.event("skipped", paper_price=paper_price, note="STOP file present")
                status = "buy skipped: STOP file"
            else:
                size = float(decision.get("size") or 1)
                cash = min(quote_free, self.max_eur)
                budget = cash * size
                need = self.min_cost(ask)
                if budget < need:
                    budget = need if cash >= need else 0
                if budget <= 0:
                    self.event("skipped", paper_price=paper_price, note=f"cash {cash:.2f} < exchange minimum {need:.2f}")
                    status = "buy skipped: below exchange minimum"
                else:
                    stop_pct = float(decision.get("stop_pct") or self.cfg["LIVE_DEFAULT_STOP_PCT"])
                    self.buy(budget, stop_pct, paper_price, decision.get("reason", "")[:200])
                    status = f"BUY {budget:.2f} {self.quote}"
        elif live_in and not paper_in:
            self.cancel_all()
            self.market_sell_all(paper_price, "paper bot exited")
            status = "SELL all"
        elif live_in:
            status = "holding"

        base_total, _, _, _ = self.balances()
        self.put("in_position", base_total * bid >= dust)
        return f"{status} · equity {equity:.2f} {self.quote} ({self.mode})"


# ---------------------------------------------------------------- CLI

def cli(con, args):
    cfg = load_env()
    lv = Live(con, cfg)
    cmd = args[0] if args else "status"
    print(f"exchange {cfg['LIVE_EXCHANGE']} · {lv.mode} · {lv.symbol} · follows '{cfg['LIVE_FOLLOW']}' · "
          f"enabled={cfg['LIVE_ENABLED']} · max {lv.max_eur} {lv.quote} · kill at -{lv.kill * 100:g}%")
    if cmd == "reset":
        for k in ("disabled", "start_equity", "in_position", "stop_id"):
            con.execute("DELETE FROM live_state WHERE k=?", (k,))
        con.commit()
        print("live state reset: next tick re-reads the account as the new start")
        return
    if not cfg["LIVE_API_KEY"]:
        print("no API keys in .env (copy .env.example to .env)")
        return
    lv.ex.load_markets()
    if cmd == "check":
        m = lv.ex.market(lv.symbol)
        bid, ask = lv.prices()
        print(f"market ok: {lv.symbol} bid {bid} ask {ask} · min order ~{lv.min_cost(ask):.2f} {lv.quote}")
        base_total, base_free, q_total, q_free = lv.balances()
        print(f"auth ok: {base_total} {lv.base}, {q_total} {lv.quote} (free {q_free})")
        print(f"open orders: {len(lv.open_orders())}")
        print("reminder: key = trade only, withdrawals OFF, IP whitelist = this server")
        if cfg["LIVE_SANDBOX"] != "1":
            print("!! LIVE_SANDBOX=0: REAL MONEY")
    elif cmd == "status":
        base_total, _, q_total, q_free = lv.balances()
        bid, _ = lv.prices()
        start = lv.get("start_equity")
        eq = base_total * bid + q_total
        print(f"equity {eq:.2f} {lv.quote}" + (f" (start {start:.2f}, {(eq / start - 1) * 100:+.2f}%)" if start else ""))
        print(f"{base_total} {lv.base} · {q_total} {lv.quote} · disabled: {lv.get('disabled')}")
        for o in lv.open_orders():
            print(f"  open {o.get('type')} {o.get('side')} {o.get('amount')} trigger {o.get('triggerPrice') or o.get('stopPrice')}")
        for r in con.execute("SELECT * FROM live_events ORDER BY id DESC LIMIT 12"):
            print(f"  {time.strftime('%m-%d %H:%M', time.localtime(r['ts']))} {r['kind']:18} {r['amount']:.6f} @ {r['price']:.2f} {r['note']}")
    elif cmd == "panic":
        lv.panic("manual panic")
        print("cancelled all orders, sold everything, live trading disabled (trader.py live reset to re-arm)")
    else:
        print(__doc__)
