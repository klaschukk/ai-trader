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
  multi  - Claude Sonnet day-trading a basket of 7 coins, picks the best setup, one position at a time (10-08)
  rotate - no LLM: buys the coin with the strongest momentum + volume, sells when it loses the VWAP (10-08)
  patient- Claude Sonnet picks the strongest coin, then rotate-style exits enforced in code: stop >= 2%,
           target >= 3%, no selling while above the 4h VWAP (10-10: does AI selection + patience beat rotate?)
  unproven - no LLM, daily: holds BTC while its last daily close is above the average of the last 100 closes,
           else cash (10-10). NOT VALIDATED: the only rule family that stayed positive in the 7-year
           backtest, but it failed the gate (drawdown 40-65%, not better than holding BTC once parameters
           are re-picked, 2025-26 negative). Observation only, never a real-money candidate. research/REPORT.md
  degen  - PAPER ONLY: Claude Opus on perpetual futures, long or short, leverage up to 10x, 7 coins (10-08)
  (aggro, an always-in Sonnet with tight stops, ran 10-05..10-08: -7% mostly fees, retired)
  (context, prompt and discipline rules for the three: brain.py)
  rule   - fixed momentum+volume rule, no LLM
  hold   - buys once, never sells
  random - coin flips with the same stop/take-profit as rule

Usage:  trader.py tick [bot...]   (every 15 min from cron; with names: only those bots, e.g. a new one)
        trader.py report    (stats + go/no-go check)
        trader.py analyze   (where each bot's result comes from: edge vs fees, win/loss sizes, exits)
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
import perp
import live

SYMBOL = "BTCUSDT"
COINS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "AVAXUSDT"]
START_CASH = 20.0          # paper balance in USDT (~EUR), mirrors the planned real stake
START_OVERRIDE = {"opus": 1000.0, "multi": 100.0, "rotate": 100.0, "degen": 100.0, "patient": 100.0, "unproven": 100.0}  # opus: 100 on 10-06, 1000 on 10-07
FEE = 0.0025               # taker fee per side at EU-licensed exchanges we could really use (Binance left the EU in 07/2026)
SLIP = 0.0002              # extra slippage on top of bid/ask
MIN_NOTIONAL = 5.0         # Binance minimum order size in USDT
LLM_BOTS = {"sonnet": "sonnet", "opus": "opus", "swing": "opus", "multi": "sonnet", "degen": "opus",
            "patient": "sonnet"}  # bot -> model
LLM_EVERY_QUARTERS = {"opus": 2, "swing": 16, "degen": 2, "patient": 2}   # opus every 30 min, swing every 4 h (subscription limits)
SWING_BOTS = {"swing"}
AGGRESSIVE_BOTS = set()  # aggro retired 10-08
MULTI_BOTS = {"multi", "rotate", "degen", "patient"}   # trade any of COINS, one position at a time
# All AI bots are off: sonnet/opus/swing since 10-09 (subscription limit), multi/degen/patient since 10-10
# (experiment closed: no edge found, see research/REPORT.md). History is kept; rule bots keep running for free.
PAUSED_BOTS = {"sonnet", "opus", "swing", "multi", "degen", "patient"}
PERP_BOTS = {"degen"}   # paper-only leveraged long/short (perp.py); never mirrored to real money
MIN_RR_PERP = 1.2
PATIENT_BOTS = {"patient"}   # AI picks the coin, exits follow rotate's patience
DAYTRADE_BOTS = {"sonnet", "opus", "multi"}  # from 10-06: active day-traders, stops forced under the last-hour low
MAX_ENTRIES_PER_DAY = 8    # code-enforced limits the LLM cannot override
MAX_STOP_PCT = 3.0
DEFAULT_STOP_PCT = 1.5
DAILY_LOSS_LIMIT = 0.10    # no new entries after -10% from the day's starting equity
UNPROVEN_BOTS = {"unproven"}   # failed the research validation gate; shown for observation, never in GATED_BOTS
TREND_DAYS = 100           # unproven: number of daily BTC closes in its average
BOTS = [*LLM_BOTS, "rotate", "unproven", "range", "grid", "rule", "hold", "random"]
GATED_BOTS = [*[b for b in LLM_BOTS if b not in PERP_BOTS], "rotate", "range", "grid"]   # candidates for real money; rule/hold/random are only yardsticks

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


def market_snapshot(symbol=SYMBOL):
    """Raw 1m candles plus derived features describing price, volume and order flow."""
    k1 = get("klines", symbol=symbol, interval="1m", limit=241)[:-1]   # drop unfinished candle
    k1h = get("klines", symbol=symbol, interval="1h", limit=49)[:-1]
    book = get("depth", symbol=symbol, limit=20)
    bt = get("ticker/bookTicker", symbol=symbol)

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
        "symbol": symbol,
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
    if symbol == SYMBOL:
        try:
            fng = requests.get("https://api.alternative.me/fng/?limit=1", timeout=10).json()["data"][0]
            features["fear_greed_index"] = f"{fng['value']} ({fng['value_classification']})"
        except Exception:
            pass  # optional context, never block a tick on it
    return {"symbol": symbol, "bid": bid, "ask": ask, "candles": k1, "features": features, "vwap": vwap}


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
    cols = [r[1] for r in con.execute("PRAGMA table_info(bots)")]
    if "start" not in cols:
        con.execute(f"ALTER TABLE bots ADD COLUMN start REAL DEFAULT {START_CASH}")
    if "symbol" not in cols:
        con.execute(f"ALTER TABLE bots ADD COLUMN symbol TEXT DEFAULT '{SYMBOL}'")
    if "symbol" not in [r[1] for r in con.execute("PRAGMA table_info(trades)")]:
        con.execute(f"ALTER TABLE trades ADD COLUMN symbol TEXT DEFAULT '{SYMBOL}'")
    for b in BOTS:
        start = START_OVERRIDE.get(b, START_CASH)
        con.execute("INSERT OR IGNORE INTO bots(name,cash,qty,entry,stop,tp,entry_ts,day,day_equity,entries_today,"
                    "last_tick,start,symbol) VALUES(?,?,0,0,0,0,0,'',?,0,0,?,?)", (b, start, start, start, SYMBOL))
    con.commit()   # don't hold the write lock through the slow LLM calls
    return con


# ---------------------------------------------------------------- paper broker

def buy(con, bot, ask, size, stop_pct, tp_pct, reason, now, symbol=SYMBOL):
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
    con.execute("UPDATE bots SET cash=?, qty=?, entry=?, stop=?, tp=?, entry_ts=?, symbol=?, "
                "entries_today=entries_today+1 WHERE name=?",
                (cash, qty_total, entry_avg, stop, tp, now, symbol, bot["name"]))
    con.execute("INSERT INTO trades(ts,bot,side,price,qty,fee,cash_after,pnl,reason,symbol) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)", (now, bot["name"], "buy", px, qty, fee, cash, 0, reason, symbol))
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
    con.execute("INSERT INTO trades(ts,bot,side,price,qty,fee,cash_after,pnl,reason,symbol) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)", (now, bot["name"], "sell", px, bot["qty"], fee, cash, pnl, reason,
                                                bot["symbol"]))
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


def rotate_decision(snaps, bot):
    """No-LLM multi-coin momentum: buy the strongest coin with buyers and volume behind it, exit under VWAP."""
    if bot["qty"] > 0:
        f = snaps[bot["symbol"]]["features"]
        if f["price_vs_vwap_4h_pct"] < 0:
            return {"action": "sell", "reason": f"{bot['symbol'][:-4]} lost VWAP"}
        return {"action": "hold", "reason": f"{bot['symbol'][:-4]} trend intact"}
    picks = [s["features"] for s in snaps.values()
             if s["features"]["price_vs_vwap_4h_pct"] > 0 and s["features"]["taker_buy_ratio_15m"] > 0.55
             and s["features"]["volume_15m_vs_4h_avg"] > 1.3 and s["features"]["ret_15m_pct"] > 0]
    if not picks:
        return {"action": "hold", "reason": "no coin with momentum + volume"}
    f = max(picks, key=lambda x: x["ret_1h_pct"])
    return {"action": "buy", "symbol": f["symbol"], "size": 1.0, "stop_pct": 2.0, "take_profit_pct": 3.0,
            "reason": f"{f['symbol'][:-4]} strongest: 1h {f['ret_1h_pct']:+.2f}%, vol x{f['volume_15m_vs_4h_avg']}"}


def daily_closes(symbol=SYMBOL, days=TREND_DAYS):
    """Closes of the last `days` finished daily candles (the one still forming is dropped)."""
    return [float(k[4]) for k in get("klines", symbol=symbol, interval="1d", limit=days + 1)[:-1]]


def trend_decision(closes, holding):
    """No LLM, daily trend filter: in BTC while the last finished daily close is above the average of the
    last TREND_DAYS closes, in cash below it. No stop, no target: the average is the only exit."""
    if not closes or len(closes) < TREND_DAYS:
        return {"action": "hold", "reason": "no daily history"}
    last, avg = closes[-1], sum(closes[-TREND_DAYS:]) / TREND_DAYS
    where = f"daily close {last:.0f} vs {TREND_DAYS}d average {avg:.0f}"
    if holding:
        return {"action": "sell" if last < avg else "hold", "reason": where}
    if last > avg:
        return {"action": "buy", "size": 1.0, "stop_pct": 0, "take_profit_pct": 0, "reason": where}
    return {"action": "hold", "reason": where}


def random_decision(holding):
    if random.random() < 1 / 8:
        if holding:
            return {"action": "sell", "reason": "coin flip"}
        return {"action": "buy", "size": 1.0, "stop_pct": 1.5, "take_profit_pct": 2.5, "reason": "coin flip"}
    return {"action": "hold", "reason": "coin flip"}


def perp_prompt(con, bot, ctx, now, price):
    """The basket prompt plus the open perp position seen as a futures trader sees it."""
    p = json.loads(brain.build_prompt(con, bot, ctx, now, MAX_ENTRIES_PER_DAY, price=price))
    pos = perp.position(con, bot["name"])
    acc = p["my_account"]
    for k in ("unrealized_pnl_pct", "entry_price_incl_fee", "position_btc", "cash_usdt"):
        acc.pop(k, None)
    if pos:
        sign = 1 if pos["side"] == "long" else -1
        liq = pos["entry"] * (1 - sign / pos["lev"] + sign * perp.MAINT)
        acc["perp_position"] = {"symbol": pos["symbol"], "side": pos["side"], "leverage": pos["lev"],
                                "entry": brain.sig(pos["entry"]), "margin_usdt": round(pos["margin"], 2),
                                "pnl_on_margin_pct": round(sign * (price / pos["entry"] - 1) * pos["lev"] * 100, 2),
                                "stop": brain.sig(pos["stop"]), "take_profit": brain.sig(pos["tp"]),
                                "liquidation": brain.sig(liq)}
    return json.dumps(p, ensure_ascii=False, separators=(",", ":"))


def perp_decision(con, bot, answer, snaps, bsnap):
    pos = perp.position(con, bot["name"])
    act = str(answer.get("action", "")).lower()
    sym = bot["symbol"]
    if act in ("long", "short", "buy") and not pos:
        picked = brain.pick_symbol(dict(answer, action="buy"), False, sym, [c for c in COINS if c in snaps])
        if picked["action"] != "buy":
            return picked, bsnap
        sym = picked["symbol"]
    cs = snaps.get(sym, bsnap)
    lows = min(float(k[3]) for k in cs["candles"][-60:])
    highs = max(float(k[2]) for k in cs["candles"][-60:])
    d = perp.validate(answer, cs["bid"], cs["ask"], lows, highs, pos["side"] if pos else None, MIN_RR_PERP)
    d["symbol"] = sym
    if pos and d["action"] == "hold":
        new = d.get("new_stop_price")
        if isinstance(new, (int, float)) and new > 0:
            better = new > pos["stop"] and new < cs["bid"] * 0.999 if pos["side"] == "long" \
                else new < pos["stop"] and new > cs["ask"] * 1.001
            if better:
                d["trail_to"] = new
    return d, cs


def run_perp(con, bot, d, cs, eq, now):
    action = d["action"]
    if action in ("long", "short"):
        if bot["entries_today"] >= MAX_ENTRIES_PER_DAY:
            d["blocked"] = "daily entry limit"
            return "hold"
        perp.open_position(con, bot, d["symbol"], action, d["leverage"], float(d["size"]),
                           cs["ask"] if action == "long" else cs["bid"], d["stop"], d["tp"], SLIP, now,
                           d.get("reason", ""))
    elif action == "close":
        pos = perp.position(con, bot["name"])
        perp.close_position(con, bot, cs["bid"] if pos["side"] == "long" else cs["ask"], SLIP, now,
                            d.get("reason", "")[:80])
    elif d.get("trail_to"):
        con.execute("UPDATE perp_pos SET stop=? WHERE bot=?", (d["trail_to"], bot["name"]))
        con.execute("UPDATE bots SET stop=? WHERE name=?", (d["trail_to"], bot["name"]))
    return action


def llm_errors(con, name):
    return con.execute("SELECT COUNT(*) FROM decisions WHERE bot=? AND (detail LIKE '%LLM error%' "
                       "OR detail LIKE '%bad LLM output%')", (name,)).fetchone()[0]


# ---------------------------------------------------------------- tick

def tick(only=None):
    """One decision round. `only` limits it to some bots (used to start a newly added bot right away)."""
    names = [n for n in BOTS if (n in only if only else n not in PAUSED_BOTS)]
    utc = datetime.now(timezone.utc)
    quarter = utc.hour * 4 + utc.minute // 15
    llm_names = [n for n in names if n in LLM_BOTS and (only or quarter % LLM_EVERY_QUARTERS.get(n, 1) == 0)]
    con = db()
    snaps = {SYMBOL: market_snapshot()}
    held = {r[0] for r in con.execute("SELECT symbol FROM bots WHERE qty > 0")}
    for sym in (COINS if MULTI_BOTS & set(names) else []) + sorted(held):
        if sym not in snaps:
            try:
                snaps[sym] = market_snapshot(sym)
            except Exception as e:
                print(f"{utc:%m-%d %H:%M} data   {sym} unavailable: {type(e).__name__}")
    snap = snaps[SYMBOL]
    f = snap["features"]
    now = int(time.time())
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    daily = None
    if "unproven" in names:
        try:
            daily = daily_closes()
        except Exception as e:
            print(f"{utc:%m-%d %H:%M} data   daily candles unavailable: {type(e).__name__}")

    def snap_of(bot):
        return snaps.get(bot["symbol"], snap)

    # 1) exits and day roll for everyone, so the models see their real position
    for name in names:
        bot = con.execute("SELECT * FROM bots WHERE name=?", (name,)).fetchone()
        if name in PERP_BOTS:
            perp.check_exits(con, bot, snap_of(bot)["candles"], SLIP, now)
        else:
            check_exits(con, bot, snap_of(bot)["candles"], now)
        bot = con.execute("SELECT * FROM bots WHERE name=?", (name,)).fetchone()
        if bot["day"] != today:
            eq = bot["cash"] + bot["qty"] * snap_of(bot)["bid"]
            con.execute("UPDATE bots SET day=?, day_equity=?, entries_today=0 WHERE name=?", (today, eq, name))
    con.commit()
    bots = {n: con.execute("SELECT * FROM bots WHERE name=?", (n,)).fetchone() for n in names}

    # 2) all models think at the same time on the same picture of the market
    ctx = brain.market_context(snap, get, SYMBOL)
    multi_ctx = brain.multi_context(snaps, get, COINS) if MULTI_BOTS & set(llm_names) else None
    prompts = {}
    for n in llm_names:
        if n in PERP_BOTS:
            prompts[n] = perp_prompt(con, bots[n], multi_ctx, now, snap_of(bots[n])["features"]["price"])
        elif n in MULTI_BOTS:
            prompts[n] = brain.build_prompt(con, bots[n], multi_ctx, now, MAX_ENTRIES_PER_DAY,
                                            price=snap_of(bots[n])["features"]["price"])
        else:
            prompts[n] = brain.build_prompt(con, bots[n], ctx, now, MAX_ENTRIES_PER_DAY)
    with ThreadPoolExecutor(max(len(llm_names), 1)) as pool:
        futures = {n: pool.submit(brain.ask, LLM_BOTS[n], prompts[n],
                                  brain.system_prompt(FEE, SLIP, n in AGGRESSIVE_BOTS, n in DAYTRADE_BOTS,
                                                      n in SWING_BOTS, n in MULTI_BOTS, n in PERP_BOTS,
                                                      n in PATIENT_BOTS), ROOT)
                   for n in llm_names}
        answers = {n: fut.result() for n, fut in futures.items()}

    # 3) execute
    decisions = {}
    for name in names:
        bot = bots[name]
        bsnap = snap_of(bot)
        eq = bot["cash"] + bot["qty"] * bsnap["bid"]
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
        elif name == "rotate":
            d = rotate_decision({c: snaps[c] for c in COINS if c in snaps}, bot)
        elif name == "unproven":
            d = trend_decision(daily, holding)
        elif name == "grid":
            def log_trade(side, px, qty, fee, cash_after, pnl, reason):
                con.execute("INSERT INTO trades(ts,bot,side,price,qty,fee,cash_after,pnl,reason) "
                            "VALUES(?,?,?,?,?,?,?,?,?)", (now, "grid", side, px, qty, fee, cash_after, pnl, reason))
            d = {"action": "hold", "reason": grid.run(con, bot, snap["candles"], f["price"], now, FEE, SLIP, log_trade)}
        elif name not in answers:   # off-quarter for a slower bot: exits already checked, no new decision
            d = {"action": "hold", "reason": "not its turn", "skipped": True}
        else:
            min_rr = (brain.MIN_RR_AGGRESSIVE if name in AGGRESSIVE_BOTS
                      else brain.MIN_RR_DAYTRADE if name in DAYTRADE_BOTS
                      else brain.MIN_RR_PATIENT if name in PATIENT_BOTS else brain.MIN_RR)
            max_stop = brain.SWING_MAX_STOP_PCT if name in SWING_BOTS else MAX_STOP_PCT
            answer = answers[name]
            if name in PERP_BOTS:
                d, bsnap = perp_decision(con, bot, answer, snaps, bsnap)
            elif name in MULTI_BOTS:
                answer = brain.pick_symbol(answer, holding, bot["symbol"], [c for c in COINS if c in snaps])
                bsnap = snaps.get(answer.get("symbol"), bsnap)
            if name not in PERP_BOTS:
                d = brain.validate(answer, bsnap["bid"], bsnap["ask"], bot, FEE, SLIP, max_stop, min_rr,
                                   min(float(k[3]) for k in bsnap["candles"][-60:]) if name in DAYTRADE_BOTS else None)
            if name in PATIENT_BOTS:
                d = brain.patient_exits(d)
                if d["action"] == "sell" and bsnap["features"]["price_vs_vwap_4h_pct"] >= 0:
                    d = dict(d, action="hold", blocked="still above the 4h VWAP: let it run")

        action = d["action"]
        if name in PERP_BOTS:
            action = run_perp(con, bot, d, bsnap, eq, now)
        elif name in MULTI_BOTS and action == "buy":
            bsnap = snaps.get(d.get("symbol"), bsnap)
        if name in PERP_BOTS:
            pass
        elif d.get("trail_to") and holding and action == "hold":
            con.execute("UPDATE bots SET stop=? WHERE name=?", (d["trail_to"], name))
        if action == "buy":
            blocked = None
            if bot["cash"] < MIN_NOTIONAL:
                blocked = "no cash"
            elif name in MULTI_BOTS and holding:
                blocked = f"already holding {bot['symbol']}"
            elif name != "hold" and bot["entries_today"] >= MAX_ENTRIES_PER_DAY:
                blocked = "daily entry limit"
            elif name != "hold" and eq < bot["day_equity"] * (1 - DAILY_LOSS_LIMIT):
                blocked = "daily loss limit"
            if blocked:
                d["blocked"] = blocked
                action = "hold"
            else:
                buy(con, bot, bsnap["ask"], float(d.get("size", 1.0)),
                    d.get("stop_pct", 0), d.get("take_profit_pct", 0), d.get("reason", ""), now,
                    bsnap["symbol"])
        elif action == "sell":
            if not sell(con, bot, bsnap["bid"], d.get("reason", ""), now):
                action = "hold"

        decisions[name] = d
        if not d.get("skipped"):
            features = multi_ctx if name in MULTI_BOTS else ctx
            con.execute("INSERT INTO decisions(ts,bot,action,detail,features) VALUES(?,?,?,?,?)",
                        (now, name, action, json.dumps(d, ensure_ascii=False),
                         json.dumps(features, ensure_ascii=False) if name in LLM_BOTS else None))
        bot = con.execute("SELECT * FROM bots WHERE name=?", (name,)).fetchone()
        psnap = snap_of(bot)
        con.execute("UPDATE bots SET last_tick=? WHERE name=?", (now, name))
        con.execute("INSERT INTO equity VALUES(?,?,?,?)",
                    (now, name, bot["cash"] + bot["qty"] * psnap["bid"], psnap["features"]["price"]))
        con.commit()
        setup = f"[{d['setup']}] " if d.get("setup") and d.get("setup") != "none" else ""
        coin = f"{d['symbol'][:-4]} " if name in MULTI_BOTS and d.get("symbol") and action in ("buy", "sell") else ""
        print(f"{datetime.now(timezone.utc):%m-%d %H:%M} {name:6} {action:4} {coin}{setup}{d.get('reason', '')[:90]}"
              + (f" [blocked: {d['blocked']}]" if d.get("blocked") else "")
              + (f" [stop -> {d['trail_to']:.4g}]" if d.get("trail_to") else ""))

    cfg = live.load_env()
    if cfg["LIVE_ENABLED"] == "1" and cfg["LIVE_FOLLOW"] in PERP_BOTS:
        print(f"{datetime.now(timezone.utc):%m-%d %H:%M} live   refused: {cfg['LIVE_FOLLOW']} is a paper-only leverage bot")
    elif cfg["LIVE_ENABLED"] == "1":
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
    """Per-bot equity, return, trades, win rate, fees, max drawdown.
    `bid`: live BTC bid, or a {symbol: bid} dict for live equity of bots holding other coins."""
    prices = bid if isinstance(bid, dict) else ({SYMBOL: bid} if bid else {})
    rows = {}
    for name in BOTS:
        b = con.execute("SELECT * FROM bots WHERE name=?", (name,)).fetchone()
        eqs = [r[0] for r in con.execute("SELECT equity FROM equity WHERE bot=? ORDER BY ts", (name,))]
        if prices.get(b["symbol"]) or (b["qty"] == 0 and prices):
            eqs.append(b["cash"] + b["qty"] * prices.get(b["symbol"], 0))
        pnls = [r[0] for r in con.execute("SELECT pnl FROM trades WHERE bot=? AND side IN ('sell','cover')", (name,))]
        fees = con.execute("SELECT COALESCE(SUM(fee),0) FROM trades WHERE bot=?", (name,)).fetchone()[0]
        peak, dd = b["start"], 0.0
        for e in eqs:
            peak = max(peak, e)
            dd = max(dd, 1 - e / peak)
        eq = eqs[-1] if eqs else b["start"]
        rows[name] = {"equity": eq, "ret": (eq / b["start"] - 1) * 100, "trades": len(pnls), "start": b["start"],
                      "wins": sum(1 for p in pnls if p > 0), "fees": fees, "dd": dd * 100,
                      "history": eqs, "qty": b["qty"], "entry": b["entry"], "symbol": b["symbol"]}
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
        import analysis
        {"tick": lambda: tick(set(sys.argv[2:]) or None), "report": report,
         "analyze": lambda: analysis.text_report(db())}.get(cmd, lambda: print(__doc__))()
