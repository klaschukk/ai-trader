#!/usr/bin/env python3
"""Paper-trading experiment: does an LLM reading live Binance flow beat dumb baselines?

Four bots trade BTCUSDT spot (long-only) on a paper balance with real prices,
real Binance fees and pessimistic fills:
  haiku  - Claude Haiku (via `claude -p` on the subscription) decides from market features
  sonnet - same prompt, Claude Sonnet: does a stronger model help?
  rule   - fixed momentum+volume rule, no LLM
  hold   - buys once, never sells
  random - coin flips with the same stop/take-profit as rule

Usage:  trader.py tick      (run every 15 min from cron)
        trader.py report    (stats + go/no-go check)
        trader.py live check|status|panic|reset   (real-money mirror, see live.py)
        ./watch             (live dashboard, see dashboard.py)
"""
import glob
import json
import math
import random
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

import live

SYMBOL = "BTCUSDT"
START_CASH = 20.0          # paper balance in USDT (~EUR), mirrors the planned real stake
FEE = 0.0025               # taker fee per side at EU-licensed exchanges we could really use (Binance left the EU in 07/2026)
SLIP = 0.0002              # extra slippage on top of bid/ask
MIN_NOTIONAL = 5.0         # Binance minimum order size in USDT
LLM_BOTS = {"haiku": "haiku", "sonnet": "sonnet"}   # bot name -> claude model
LLM_TIMEOUT = 150
MAX_ENTRIES_PER_DAY = 8    # code-enforced limits the LLM cannot override
MAX_STOP_PCT = 3.0
DEFAULT_STOP_PCT = 1.5
DAILY_LOSS_LIMIT = 0.10    # no new entries after -10% from the day's starting equity
BOTS = [*LLM_BOTS, "rule", "hold", "random"]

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
    for b in BOTS:
        con.execute("INSERT OR IGNORE INTO bots VALUES(?,?,0,0,0,0,0,'',?,0,0)",
                    (b, START_CASH, START_CASH))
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


def random_decision(holding):
    if random.random() < 1 / 8:
        if holding:
            return {"action": "sell", "reason": "coin flip"}
        return {"action": "buy", "size": 1.0, "stop_pct": 1.5, "take_profit_pct": 2.5, "reason": "coin flip"}
    return {"action": "hold", "reason": "coin flip"}


LLM_SYSTEM = """You are the decision engine of a small crypto paper-trading bot.
Market: BTCUSDT spot, long-only (you can only buy, sell what you hold, or wait).
Every trade costs {FEE_PCT}% fee per side plus spread/slippage, so a round trip costs ~{RT_PCT}%.
Small edges get eaten by fees: only trade when you expect a move clearly larger than that.
Waiting is a valid and often correct decision.
You get market features computed from the last 4 hours of 1-minute Binance data:
returns, volume vs average, taker buy ratio (share of volume from aggressive buyers),
trade count vs average, distance from 4h VWAP, 1h volatility, order book imbalance
(-1 = all asks, +1 = all bids in the top 20 levels), distance from the 24h high/low,
the crypto Fear & Greed index, and the current UTC session.
Reply with ONLY a JSON object, no prose, no code fences:
{"action": "buy"|"sell"|"hold", "size": 0.25|0.5|1.0, "stop_pct": number, "take_profit_pct": number,
 "confidence": 0..1, "reason": "one short sentence in Russian"}
size/stop_pct/take_profit_pct matter only for buy. stop_pct is the stop-loss distance in percent
below entry and is mandatory for buys (max 3)."""


def llm_system():
    return (LLM_SYSTEM.replace("{FEE_PCT}", f"{FEE * 100:g}")
            .replace("{RT_PCT}", f"{(FEE + SLIP) * 200 + 0.02:.2f}"))


def llm_errors(con, name):
    return con.execute("SELECT COUNT(*) FROM decisions WHERE bot=? AND (detail LIKE '%LLM error%' "
                       "OR detail LIKE '%bad LLM output%')", (name,)).fetchone()[0]


def claude_bin():
    found = sorted(glob.glob("/root/.vscode-server/extensions/anthropic.claude-code-*/resources/native-binary/claude"),
                   key=lambda p: [int(x) if x.isdigit() else x for x in p.split("claude-code-")[1].split("-")[0].split(".")])
    return found[-1] if found else "claude"


def llm_decision(con, bot, f, now):
    holding = bot["qty"] > 0
    recent = con.execute("SELECT ts, side, price, pnl, reason FROM trades WHERE bot=? "
                         "ORDER BY id DESC LIMIT 6", (bot["name"],)).fetchall()
    state = {
        "cash_usdt": round(bot["cash"], 4),
        "position_btc": bot["qty"],
        "position_value_usdt": round(bot["qty"] * f["price"], 4),
        "entry_price_incl_fee": round(bot["entry"], 2) if holding else None,
        "unrealized_pnl_pct": round((f["price"] / bot["entry"] - 1) * 100, 3) if holding else None,
        "stop_price": round(bot["stop"], 2) if holding else None,
        "take_profit_price": round(bot["tp"], 2) if holding else None,
        "minutes_in_position": round((now - bot["entry_ts"]) / 60) if holding else None,
        "entries_used_today": f"{bot['entries_today']}/{MAX_ENTRIES_PER_DAY}",
        "my_recent_trades": [dict(r) | {"ts": datetime.fromtimestamp(r["ts"], timezone.utc).strftime("%m-%d %H:%M")}
                             for r in recent],
    }
    prompt = json.dumps({"market": f, "my_account": state}, ensure_ascii=False)
    cmd = [claude_bin(), "-p", prompt, "--model", LLM_BOTS[bot["name"]], "--tools", "",
           "--system-prompt", llm_system(), "--no-session-persistence", "--output-format", "json"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=LLM_TIMEOUT, cwd=ROOT)
        text = json.loads(out.stdout)["result"]
        d = json.loads(text[text.index("{"):text.rindex("}") + 1])
    except Exception as e:  # no answer = no trade
        return {"action": "hold", "reason": f"LLM error: {type(e).__name__}: {str(e)[:200]}"}
    if d.get("action") not in ("buy", "sell", "hold"):
        return {"action": "hold", "reason": f"bad LLM output: {text[:200]}"}
    if d["action"] == "buy":
        d["size"] = d.get("size") if d.get("size") in (0.25, 0.5, 1.0, 1) else 0.5
        stop = d.get("stop_pct")
        d["stop_pct"] = min(float(stop), MAX_STOP_PCT) if isinstance(stop, (int, float)) and stop > 0 else DEFAULT_STOP_PCT
        tp = d.get("take_profit_pct")
        d["take_profit_pct"] = float(tp) if isinstance(tp, (int, float)) and tp > 0 else 0
    return d


# ---------------------------------------------------------------- tick

def tick():
    con = db()
    snap = market_snapshot()
    f = snap["features"]
    now = int(time.time())
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    decisions = {}
    for name in BOTS:
        bot = con.execute("SELECT * FROM bots WHERE name=?", (name,)).fetchone()
        check_exits(con, bot, snap["candles"], now)
        bot = con.execute("SELECT * FROM bots WHERE name=?", (name,)).fetchone()
        eq = bot["cash"] + bot["qty"] * snap["bid"]
        if bot["day"] != today:
            con.execute("UPDATE bots SET day=?, day_equity=?, entries_today=0 WHERE name=?", (today, eq, name))
            bot = con.execute("SELECT * FROM bots WHERE name=?", (name,)).fetchone()
        holding = bot["qty"] > 0

        if name == "hold":
            d = {"action": "buy", "size": 1.0, "reason": "buy and hold"} if bot["cash"] >= MIN_NOTIONAL \
                else {"action": "hold", "reason": "buy and hold"}
        elif name == "rule":
            d = rule_decision(f, holding)
        elif name == "random":
            d = random_decision(holding)
        else:
            d = llm_decision(con, bot, f, now)

        action = d["action"]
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
        con.execute("INSERT INTO decisions(ts,bot,action,detail,features) VALUES(?,?,?,?,?)",
                    (now, name, action, json.dumps(d, ensure_ascii=False),
                     json.dumps(f) if name in LLM_BOTS else None))
        bot = con.execute("SELECT * FROM bots WHERE name=?", (name,)).fetchone()
        con.execute("UPDATE bots SET last_tick=? WHERE name=?", (now, name))
        con.execute("INSERT INTO equity VALUES(?,?,?,?)",
                    (now, name, bot["cash"] + bot["qty"] * snap["bid"], f["price"]))
        con.commit()
        print(f"{datetime.now(timezone.utc):%m-%d %H:%M} {name:6} {action:4} {d.get('reason', '')[:90]}"
              + (f" [blocked: {d['blocked']}]" if d.get("blocked") else ""))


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
        peak, dd = START_CASH, 0.0
        for e in eqs:
            peak = max(peak, e)
            dd = max(dd, 1 - e / peak)
        eq = eqs[-1] if eqs else START_CASH
        rows[name] = {"equity": eq, "ret": (eq / START_CASH - 1) * 100, "trades": len(pnls),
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
    print(f"running {(time.time() - first) / 86400:.1f} days, start {START_CASH} USDT per bot\n")
    print(f"{'bot':7}{'equity':>9}{'return':>9}{'trades':>8}{'win%':>7}{'fees':>7}{'maxDD':>8}")
    rows = bot_stats(con)
    for name, r in rows.items():
        win = r["wins"] / r["trades"] * 100 if r["trades"] else 0
        print(f"{name:7}{r['equity']:9.3f}{r['ret']:8.2f}%{r['trades']:8}{win:6.0f}%{r['fees']:7.3f}{r['dd']:7.1f}%")

    for name in LLM_BOTS:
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
        {"tick": tick, "report": report}.get(cmd, lambda: print(__doc__))()
