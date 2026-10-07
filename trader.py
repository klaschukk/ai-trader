#!/usr/bin/env python3
"""Paper-trading experiment: does an LLM reading live Binance flow beat dumb baselines?

Four bots trade BTCUSDT spot (long-only) on a paper balance with real prices,
real Binance fees and pessimistic fills:
  (haiku ran 10-04..10-06 and was removed to save subscription limits: it mirrored sonnet)
  sonnet - same playbook and data, Claude Sonnet (active day-trader with structure stops since 10-06)
  opus   - same, Claude Opus, 1000 paper, thinks every 30 min (active day-trader since 10-06)
  swing  - Claude Opus as a swing trader, every 4 h, daily/4h structure, targets 3-6% (added 10-06)
  range  - mean reversion, no LLM: buys stretched dips under the 4h VWAP, sells at the VWAP (added 10-06)
  grid   - grid bot, no LLM: a lot at every 1% level down, each sold 1% higher (added 10-06, grid.py)
  aggro  - Claude Sonnet as an always-in momentum day-trader (target only has to cover costs); added later
  (context, prompt and discipline rules for the three: brain.py)
  rule   - fixed momentum+volume rule, no LLM
  hold   - buys once, never sells
  random - coin flips with the same stop/take-profit as rule

Usage:  trader.py tick [bot...]   (every 15 min from cron; with names: only those bots, e.g. a new one)
        trader.py report    (stats + go/no-go check)
        trader.py live check|status|panic|reset   (real-money mirror, see live.py)
        ./watch             (live dashboard, see dashboard.py)
"""
import json
import math
import random
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import requests

import brain
import grid
import live

SYMBOL = "BTCUSDT"
START_CASH = 20.0          # paper balance in USDT (~EUR), mirrors the planned real stake
START_OVERRIDE = {"opus": 1000.0}  # user's call: 100 on 10-06, 1000 on 10-07 (history scaled x10)
FEE = 0.0025               # taker fee per side at EU-licensed exchanges we could really use (Binance left the EU in 07/2026)
SLIP = 0.0002              # extra slippage on top of bid/ask
MIN_NOTIONAL = 5.0         # Binance minimum order size in USDT
LLM_BOTS = {"sonnet": "sonnet", "opus": "opus", "aggro": "sonnet", "swing": "opus"}   # bot -> claude model
LLM_EVERY_QUARTERS = {"opus": 2, "swing": 16}   # opus every 30 min, swing every 4 h (subscription limits)
SWING_BOTS = {"swing"}
AGGRESSIVE_BOTS = {"aggro"}  # always-in, tight stops of its own choosing
DAYTRADE_BOTS = {"sonnet", "opus"}  # from 10-06: active day-traders, stops forced under the last-hour low
MAX_ENTRIES_PER_DAY = 8    # code-enforced limits the LLM cannot override
MAX_STOP_PCT = 3.0
DEFAULT_STOP_PCT = 1.5
DAILY_LOSS_LIMIT = 0.10    # no new entries after -10% from the day's starting equity
BOTS = [*LLM_BOTS, "range", "grid", "rule", "hold", "random"]
GATED_BOTS = [*LLM_BOTS, "range", "grid"]   # candidates for real money; rule/hold/random are only yardsticks

ROOT = Path(__file__).resolve().parent
DB = ROOT / "data" / "trader.db"
API = "https://data-api.binance.vision/api/v3"


# ---------------------------------------------------------------- market data

def get(path, **params):
    r = requests.get(f"{API}/{path}", params=params, timeout=15)
    r.raise_for_status()
    return r.json()


def session_name(hour):
    if hour < 7:
        return "asia"
    if hour < 13:
        return "europe"
    if hour < 21:
        return "us"
    return "late-us/quiet"


def market_snapshot():
    """Raw 1m candles plus derived features describing price, volume and order flow."""
    k1 = get("klines", symbol=SYMBOL, interval="1m", limit=241)[:-1]   # drop unfinished candle
    k1h = get("klines", symbol=SYMBOL, interval="1h", limit=49)[:-1]
    book = get("depth", symbol=SYMBOL, limit=20)
    bt = get("ticker/bookTicker", symbol=SYMBOL)

    closes = [float(k[4]) for k in k1]
    vols = [float(k[5]) for k in k1]
    taker_buy = [float(k[9]) for k in k1]
    quote = [float(k[7]) for k in k1]
    trades = [int(k[8]) for k in k1]
    price = closes[-1]

    def ret(n):
        return round((price / closes[-n - 1] - 1) * 100, 3)

    def tbr(n):
        v = sum(vols[-n:])
        return round(sum(taker_buy[-n:]) / v, 3) if v else 0.5

    vol15 = sum(vols[-15:])
    avg15 = sum(vols) / (len(vols) / 15)
    vwap = sum(quote) / sum(vols)
    rets = [closes[i] / closes[i - 1] - 1 for i in range(len(closes) - 60, len(closes))]
    mean = sum(rets) / len(rets)
    vol_1h = math.sqrt(sum((r - mean) ** 2 for r in rets) / len(rets)) * math.sqrt(60) * 100
    bid_q = sum(float(q) for _, q in book["bids"])
    ask_q = sum(float(q) for _, q in book["asks"])
    bid, ask = float(bt["bidPrice"]), float(bt["askPrice"])
    hour = datetime.now(timezone.utc).hour
    high24 = max(float(k[2]) for k in k1h[-24:])
    low24 = min(float(k[3]) for k in k1h[-24:])

    features = {
        "price": price,
        "spread_bps": round((ask - bid) / price * 1e4, 2),
        "ret_15m_pct": ret(15),
        "ret_1h_pct": ret(60),
        "ret_4h_pct": ret(239),
        "ret_24h_pct": round((price / float(k1h[-24][4]) - 1) * 100, 3),
        "volume_15m_vs_4h_avg": round(vol15 / avg15, 2),
        "taker_buy_ratio_15m": tbr(15),
        "taker_buy_ratio_1h": tbr(60),
        "trades_15m_vs_4h_avg": round(sum(trades[-15:]) / (sum(trades) / 16), 2),
        "price_vs_vwap_4h_pct": round((price / vwap - 1) * 100, 3),
        "volatility_1h_pct": round(vol_1h, 3),
        "book_imbalance_top20": round((bid_q - ask_q) / (bid_q + ask_q), 3),
        "pct_below_24h_high": round((high24 / price - 1) * 100, 3),
        "pct_above_24h_low": round((price / low24 - 1) * 100, 3),
        "session_utc": session_name(hour),
        "utc_hour": hour,
        "last_8h_closes_hourly": [round(float(k[4])) for k in k1h[-8:]],
    }
    try:
        fng = requests.get("https://api.alternative.me/fng/?limit=1", timeout=10).json()["data"][0]
        features["fear_greed_index"] = f"{fng['value']} ({fng['value_classification']})"
    except Exception:
        pass  # optional context, never block a tick on it
    return {"bid": bid, "ask": ask, "candles": k1, "features": features, "vwap": vwap}


# ---------------------------------------------------------------- storage

def db():
    DB.parent.mkdir(exist_ok=True)
    con = sqlite3.connect(DB, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")   # the live dashboard reads while a tick writes
    con.executescript("""
    CREATE TABLE IF NOT EXISTS bots(name TEXT PRIMARY KEY, cash REAL, qty REAL, entry REAL,
        stop REAL, tp REAL, entry_ts INTEGER, day TEXT, day_equity REAL, entries_today INTEGER,
        last_tick INTEGER);
    CREATE TABLE IF NOT EXISTS trades(id INTEGER PRIMARY KEY, ts INTEGER, bot TEXT, side TEXT,
        price REAL, qty REAL, fee REAL, cash_after REAL, pnl REAL, reason TEXT);
    CREATE TABLE IF NOT EXISTS decisions(id INTEGER PRIMARY KEY, ts INTEGER, bot TEXT,
        action TEXT, detail TEXT, features TEXT);
    CREATE TABLE IF NOT EXISTS equity(ts INTEGER, bot TEXT, equity REAL, price REAL);
    """)
    if "start" not in [r[1] for r in con.execute("PRAGMA table_info(bots)")]:
        con.execute(f"ALTER TABLE bots ADD COLUMN start REAL DEFAULT {START_CASH}")
    for b in BOTS:
        start = START_OVERRIDE.get(b, START_CASH)
        con.execute("INSERT OR IGNORE INTO bots VALUES(?,?,0,0,0,0,0,'',?,0,0,?)", (b, start, start, start))
    con.commit()   # don't hold the write lock through the slow LLM calls
    return con


# ---------------------------------------------------------------- paper broker

def buy(con, bot, ask, size, stop_pct, tp_pct, reason, now):
    spend = bot["cash"] * size
    if spend < MIN_NOTIONAL:
        spend = bot["cash"] if bot["cash"] >= MIN_NOTIONAL else 0
    if spend <= 0:
        return False
    px = ask * (1 + SLIP)
    fee = spend * FEE
    qty = (spend - fee) / px
    cash = bot["cash"] - spend
    # cost basis includes the entry fee, so pnl on exit is the honest net figure
    entry = spend / qty
    stop = px * (1 - stop_pct / 100) if stop_pct else 0
    tp = px * (1 + tp_pct / 100) if tp_pct else 0
    qty_total = bot["qty"] + qty
    entry_avg = (bot["entry"] * bot["qty"] + entry * qty) / qty_total
    con.execute("UPDATE bots SET cash=?, qty=?, entry=?, stop=?, tp=?, entry_ts=?, "
                "entries_today=entries_today+1 WHERE name=?",
                (cash, qty_total, entry_avg, stop, tp, now, bot["name"]))
    con.execute("INSERT INTO trades(ts,bot,side,price,qty,fee,cash_after,pnl,reason) "
                "VALUES(?,?,?,?,?,?,?,?,?)", (now, bot["name"], "buy", px, qty, fee, cash, 0, reason))
    return True


def sell(con, bot, px_raw, reason, now):
    if bot["qty"] <= 0:
        return False
    px = px_raw * (1 - SLIP)
    gross = bot["qty"] * px
    fee = gross * FEE
    cash = bot["cash"] + gross - fee
    pnl = gross - fee - bot["qty"] * bot["entry"]
    con.execute("UPDATE bots SET cash=?, qty=0, entry=0, stop=0, tp=0, entry_ts=0 WHERE name=?",
                (cash, bot["name"]))
    con.execute("INSERT INTO trades(ts,bot,side,price,qty,fee,cash_after,pnl,reason) "
                "VALUES(?,?,?,?,?,?,?,?,?)", (now, bot["name"], "sell", px, bot["qty"], fee, cash, pnl, reason))
    return True


def check_exits(con, bot, candles, now):
    """Stop / take-profit against every 1m candle since the last tick (stop wins ties: pessimistic)."""
    if bot["qty"] <= 0 or not (bot["stop"] or bot["tp"]):
        return
    since = max(bot["last_tick"], bot["entry_ts"]) * 1000
    for k in candles:
        if k[0] < since:
            continue
        low, high = float(k[3]), float(k[2])
        if bot["stop"] and low <= bot["stop"]:
            sell(con, bot, bot["stop"], "stop-loss", now)
            return
        if bot["tp"] and high >= bot["tp"]:
            sell(con, bot, bot["tp"], "take-profit", now)
            return


# ---------------------------------------------------------------- strategies

def rule_decision(f, holding):
    if not holding:
        if (f["price_vs_vwap_4h_pct"] > 0 and f["taker_buy_ratio_15m"] > 0.55
                and f["volume_15m_vs_4h_avg"] > 1.3 and f["ret_15m_pct"] > 0):
            return {"action": "buy", "size": 1.0, "stop_pct": 1.5, "take_profit_pct": 2.5,
                    "reason": "above VWAP + buyer aggression + volume spike"}
        return {"action": "hold", "reason": "no setup"}
    if f["price_vs_vwap_4h_pct"] < 0:
        return {"action": "sell", "reason": "lost VWAP"}
    return {"action": "hold", "reason": "trend intact"}


def range_decision(f, holding):
    """Mean reversion for chop: buy a stretched dip under the 4h VWAP once selling eases, target the VWAP."""
    if holding:
        return {"action": "hold", "reason": "waiting for the VWAP"}
    gap = -f["price_vs_vwap_4h_pct"]
    if gap >= 0.8 and f["taker_buy_ratio_15m"] >= 0.5 and f["ret_15m_pct"] > -0.25 and f["ret_4h_pct"] > -2.5:
        return {"action": "buy", "size": 1.0, "stop_pct": 1.2, "take_profit_pct": round(gap, 3),
                "reason": f"{gap:.2f}% under VWAP, selling eased"}
    return {"action": "hold", "reason": "no stretch"}


def random_decision(holding):
    if random.random() < 1 / 8:
        if holding:
            return {"action": "sell", "reason": "coin flip"}
        return {"action": "buy", "size": 1.0, "stop_pct": 1.5, "take_profit_pct": 2.5, "reason": "coin flip"}
    return {"action": "hold", "reason": "coin flip"}


def llm_errors(con, name):
    return con.execute("SELECT COUNT(*) FROM decisions WHERE bot=? AND (detail LIKE '%LLM error%' "
                       "OR detail LIKE '%bad LLM output%')", (name,)).fetchone()[0]


# ---------------------------------------------------------------- tick

def tick(only=None):
    """One decision round. `only` limits it to some bots (used to start a newly added bot right away)."""
    names = [n for n in BOTS if not only or n in only]
    utc = datetime.now(timezone.utc)
    quarter = utc.hour * 4 + utc.minute // 15
    llm_names = [n for n in names if n in LLM_BOTS and (only or quarter % LLM_EVERY_QUARTERS.get(n, 1) == 0)]
    con = db()
    snap = market_snapshot()
    f = snap["features"]
    now = int(time.time())
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    # 1) exits and day roll for everyone, so the models see their real position
    for name in names:
        bot = con.execute("SELECT * FROM bots WHERE name=?", (name,)).fetchone()
        check_exits(con, bot, snap["candles"], now)
        bot = con.execute("SELECT * FROM bots WHERE name=?", (name,)).fetchone()
        if bot["day"] != today:
            eq = bot["cash"] + bot["qty"] * snap["bid"]
            con.execute("UPDATE bots SET day=?, day_equity=?, entries_today=0 WHERE name=?", (today, eq, name))
    con.commit()
    bots = {n: con.execute("SELECT * FROM bots WHERE name=?", (n,)).fetchone() for n in names}

    # 2) all models think at the same time on the same picture of the market
    ctx = brain.market_context(snap, get, SYMBOL)
    prompts = {n: brain.build_prompt(con, bots[n], ctx, now, MAX_ENTRIES_PER_DAY) for n in llm_names}
    with ThreadPoolExecutor(max(len(llm_names), 1)) as pool:
        futures = {n: pool.submit(brain.ask, LLM_BOTS[n], prompts[n],
                                  brain.system_prompt(FEE, SLIP, n in AGGRESSIVE_BOTS, n in DAYTRADE_BOTS, n in SWING_BOTS), ROOT) for n in llm_names}
        answers = {n: fut.result() for n, fut in futures.items()}

    # 3) execute
    decisions = {}
    for name in names:
        bot = bots[name]
        eq = bot["cash"] + bot["qty"] * snap["bid"]
        holding = bot["qty"] > 0

        if name == "hold":
            d = {"action": "buy", "size": 1.0, "reason": "buy and hold"} if bot["cash"] >= MIN_NOTIONAL \
                else {"action": "hold", "reason": "buy and hold"}
        elif name == "rule":
            d = rule_decision(f, holding)
        elif name == "random":
            d = random_decision(holding)
        elif name == "range":
            d = range_decision(f, holding)
        elif name == "grid":
            def log_trade(side, px, qty, fee, cash_after, pnl, reason):
                con.execute("INSERT INTO trades(ts,bot,side,price,qty,fee,cash_after,pnl,reason) "
                            "VALUES(?,?,?,?,?,?,?,?,?)", (now, "grid", side, px, qty, fee, cash_after, pnl, reason))
            d = {"action": "hold", "reason": grid.run(con, bot, snap["candles"], f["price"], now, FEE, SLIP, log_trade)}
        elif name not in answers:   # off-quarter for a slower bot: exits already checked, no new decision
            d = {"action": "hold", "reason": "not its turn", "skipped": True}
        else:
            min_rr = (brain.MIN_RR_AGGRESSIVE if name in AGGRESSIVE_BOTS
                      else brain.MIN_RR_DAYTRADE if name in DAYTRADE_BOTS else brain.MIN_RR)
            max_stop = brain.SWING_MAX_STOP_PCT if name in SWING_BOTS else MAX_STOP_PCT
            d = brain.validate(answers[name], snap["bid"], snap["ask"], bot, FEE, SLIP, max_stop, min_rr,
                               ctx["intraday"]["low_last_hour"] if name in DAYTRADE_BOTS else None)

        action = d["action"]
        if d.get("trail_to") and holding and action == "hold":
            con.execute("UPDATE bots SET stop=? WHERE name=?", (d["trail_to"], name))
        if action == "buy":
            blocked = None
            if bot["cash"] < MIN_NOTIONAL:
                blocked = "no cash"
            elif name != "hold" and bot["entries_today"] >= MAX_ENTRIES_PER_DAY:
                blocked = "daily entry limit"
            elif name != "hold" and eq < bot["day_equity"] * (1 - DAILY_LOSS_LIMIT):
                blocked = "daily loss limit"
            if blocked:
                d["blocked"] = blocked
                action = "hold"
            else:
                buy(con, bot, snap["ask"], float(d.get("size", 1.0)),
                    d.get("stop_pct", 0), d.get("take_profit_pct", 0), d.get("reason", ""), now)
        elif action == "sell":
            if not sell(con, bot, snap["bid"], d.get("reason", ""), now):
                action = "hold"

        decisions[name] = d
        if not d.get("skipped"):
            con.execute("INSERT INTO decisions(ts,bot,action,detail,features) VALUES(?,?,?,?,?)",
                        (now, name, action, json.dumps(d, ensure_ascii=False),
                         json.dumps(ctx, ensure_ascii=False) if name in LLM_BOTS else None))
        bot = con.execute("SELECT * FROM bots WHERE name=?", (name,)).fetchone()
        con.execute("UPDATE bots SET last_tick=? WHERE name=?", (now, name))
        con.execute("INSERT INTO equity VALUES(?,?,?,?)",
                    (now, name, bot["cash"] + bot["qty"] * snap["bid"], f["price"]))
        con.commit()
        setup = f"[{d['setup']}] " if d.get("setup") and d.get("setup") != "none" else ""
        print(f"{datetime.now(timezone.utc):%m-%d %H:%M} {name:6} {action:4} {setup}{d.get('reason', '')[:90]}"
              + (f" [blocked: {d['blocked']}]" if d.get("blocked") else "")
              + (f" [stop -> {d['trail_to']:.0f}]" if d.get("trail_to") else ""))

    cfg = live.load_env()
    if cfg["LIVE_ENABLED"] == "1":
        follow = cfg["LIVE_FOLLOW"]
        lv = live.Live(con, cfg)
        try:
            msg = lv.sync(con.execute("SELECT * FROM bots WHERE name=?", (follow,)).fetchone(),
                          decisions.get(follow, {}), f["price"], now)
        except Exception as e:  # the paper experiment must keep running whatever the exchange does
            msg = f"ERROR {type(e).__name__}: {str(e)[:200]}"
            lv.event("error", note=msg)
        print(f"{datetime.now(timezone.utc):%m-%d %H:%M} live   {msg}")


# ---------------------------------------------------------------- report

def bot_stats(con, bid=None):
    """Per-bot equity, return, trades, win rate, fees, max drawdown (live equity if bid given)."""
    rows = {}
    for name in BOTS:
        b = con.execute("SELECT * FROM bots WHERE name=?", (name,)).fetchone()
        eqs = [r[0] for r in con.execute("SELECT equity FROM equity WHERE bot=? ORDER BY ts", (name,))]
        if bid:
            eqs.append(b["cash"] + b["qty"] * bid)
        pnls = [r[0] for r in con.execute("SELECT pnl FROM trades WHERE bot=? AND side='sell'", (name,))]
        fees = con.execute("SELECT COALESCE(SUM(fee),0) FROM trades WHERE bot=?", (name,)).fetchone()[0]
        peak, dd = b["start"], 0.0
        for e in eqs:
            peak = max(peak, e)
            dd = max(dd, 1 - e / peak)
        eq = eqs[-1] if eqs else b["start"]
        rows[name] = {"equity": eq, "ret": (eq / b["start"] - 1) * 100, "trades": len(pnls), "start": b["start"],
                      "wins": sum(1 for p in pnls if p > 0), "fees": fees, "dd": dd * 100,
                      "history": eqs, "qty": b["qty"], "entry": b["entry"]}
    return rows


def gate(rows, name):
    """The go/no-go rule agreed before the experiment: (short label, long label, passed)."""
    r = rows[name]
    return [
        ("profit", "net profit > 0", r["ret"] > 0),
        (">hold", "beats buy&hold", r["ret"] > rows["hold"]["ret"]),
        (">rule", "beats rule (no AI)", r["ret"] > rows["rule"]["ret"]),
        (">random", "beats random", r["ret"] > rows["random"]["ret"]),
        (f"{r['trades']}/50 trades", "at least 50 closed trades", r["trades"] >= 50),
        ("DD<=15%", "max drawdown <= 15%", r["dd"] <= 15),
    ]


def report():
    con = db()
    first = con.execute("SELECT MIN(ts) FROM equity").fetchone()[0]
    if not first:
        print("no ticks yet")
        return
    print(f"running {(time.time() - first) / 86400:.1f} days, paper money, returns in % of each bot's start\n")
    print(f"{'bot':7}{'equity':>9}{'return':>9}{'trades':>8}{'win%':>7}{'fees':>7}{'maxDD':>8}")
    rows = bot_stats(con)
    for name, r in rows.items():
        win = r["wins"] / r["trades"] * 100 if r["trades"] else 0
        print(f"{name:7}{r['equity']:9.3f}{r['ret']:8.2f}%{r['trades']:8}{win:6.0f}%{r['fees']:7.3f}{r['dd']:7.1f}%")

    for name in GATED_BOTS:
        checks = gate(rows, name)
        print(f"\ngo/no-go for real money - {name}:")
        for _, label, ok in checks:
            print(f"  [{'x' if ok else ' '}] {label}")
        print("  => " + ("GO (start with 20, not more)" if all(ok for *_, ok in checks) else "NOT YET"))
        acts = dict(con.execute("SELECT action, COUNT(*) FROM decisions WHERE bot=? GROUP BY action", (name,)).fetchall())
        print(f"  activity: {sum(acts.values())} checks, buy {acts.get('buy', 0)}, sell {acts.get('sell', 0)}, "
              f"wait {acts.get('hold', 0)}, LLM errors {llm_errors(con, name)}")
        print(f"  last {name} decisions:")
        for r in con.execute("SELECT ts, action, detail FROM decisions WHERE bot=? ORDER BY id DESC LIMIT 6", (name,)):
            reason = json.loads(r["detail"]).get("reason", "")
            print(f"    {datetime.fromtimestamp(r['ts'], timezone.utc):%m-%d %H:%M} {r['action']:4} {reason[:100]}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "live":
        live.cli(db(), sys.argv[2:])
    else:
        {"tick": lambda: tick(set(sys.argv[2:]) or None), "report": report}.get(cmd, lambda: print(__doc__))()
