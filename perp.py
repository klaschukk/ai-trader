"""Paper perpetual futures for the degen bot: long or short, leverage, liquidation-aware stops.

PAPER ONLY. Leveraged derivatives are not available to the account this project could use for real money,
and live.py refuses to mirror these bots.

Accounting trick: a position is stored in the ordinary bots row with a signed qty (short < 0) and cash
adjusted so that  cash + qty * price  is always the exact account equity. Everything that already reads
bots (equity history, report, dashboard) keeps working unchanged.
"""
FEE = 0.0005          # perp taker fee per side
MAINT = 0.005         # maintenance margin: liquidation sits at ~1/leverage - 0.5% adverse move
MAX_LEV = 10
STOP_SHARE_OF_LIQ = 0.8   # the stop must sit within 80% of the distance to liquidation


def setup(con):
    con.execute("CREATE TABLE IF NOT EXISTS perp_pos(bot TEXT PRIMARY KEY, symbol TEXT, side TEXT, qty REAL, "
                "entry REAL, lev REAL, margin REAL, stop REAL, tp REAL, ts INTEGER)")


def position(con, bot_name):
    setup(con)
    return con.execute("SELECT * FROM perp_pos WHERE bot=?", (bot_name,)).fetchone()


def max_leverage_for_stop(stop_dist):
    """Highest leverage whose liquidation is comfortably beyond a stop this far away (fraction)."""
    lev = int(STOP_SHARE_OF_LIQ / (stop_dist + STOP_SHARE_OF_LIQ * MAINT))
    return max(1, min(MAX_LEV, lev))


def open_position(con, bot, symbol, side, lev, size, price, stop, tp, slip, now, reason):
    setup(con)
    equity = bot["cash"] + bot["qty"] * price
    margin = equity * size
    px = price * (1 + slip) if side == "long" else price * (1 - slip)
    notional = margin * lev
    q = notional / px
    fee = notional * FEE
    if side == "long":
        cash, qty = bot["cash"] - fee - q * px, q
    else:
        cash, qty = bot["cash"] - fee + q * px, -q
    con.execute("UPDATE bots SET cash=?, qty=?, entry=?, stop=?, tp=?, entry_ts=?, symbol=?, "
                "entries_today=entries_today+1 WHERE name=?", (cash, qty, px, stop, tp, now, symbol, bot["name"]))
    con.execute("INSERT OR REPLACE INTO perp_pos VALUES(?,?,?,?,?,?,?,?,?,?)",
                (bot["name"], symbol, side, q, px, lev, margin, stop, tp, now))
    con.execute("INSERT INTO trades(ts,bot,side,price,qty,fee,cash_after,pnl,reason,symbol) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (now, bot["name"], "buy" if side == "long" else "short", px, q, fee, cash, 0,
                 f"{side.upper()} x{lev:g} · {reason}", symbol))


def close_position(con, bot, exit_raw, slip, now, reason):
    pos = position(con, bot["name"])
    if not pos:
        return False
    long_ = pos["side"] == "long"
    px = exit_raw * (1 - slip) if long_ else exit_raw * (1 + slip)
    fee = pos["qty"] * px * FEE
    cash = bot["cash"] + bot["qty"] * px - fee          # signed qty closes both sides
    pnl = (px - pos["entry"]) * pos["qty"] * (1 if long_ else -1) - fee - pos["qty"] * pos["entry"] * FEE
    con.execute("UPDATE bots SET cash=?, qty=0, entry=0, stop=0, tp=0, entry_ts=0 WHERE name=?", (cash, bot["name"]))
    con.execute("DELETE FROM perp_pos WHERE bot=?", (bot["name"],))
    con.execute("INSERT INTO trades(ts,bot,side,price,qty,fee,cash_after,pnl,reason,symbol) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (now, bot["name"], "sell" if long_ else "cover", px, pos["qty"], fee, cash, pnl,
                 f"{reason} ({pos['side']} x{pos['lev']:g})", pos["symbol"]))
    return True


def check_exits(con, bot, candles, slip, now):
    """Stop / take-profit / liquidation on every 1m candle since the last tick. The stop wins ties."""
    pos = position(con, bot["name"])
    if not pos:
        return
    long_ = pos["side"] == "long"
    liq = pos["entry"] * (1 - 1 / pos["lev"] + MAINT) if long_ else pos["entry"] * (1 + 1 / pos["lev"] - MAINT)
    since = max(bot["last_tick"], pos["ts"]) * 1000
    for k in candles:
        if k[0] < since:
            continue
        low, high = float(k[3]), float(k[2])
        adverse, favourable = (low, high) if long_ else (high, low)
        hit = (lambda p: adverse <= p) if long_ else (lambda p: adverse >= p)
        gain = (lambda p: favourable >= p) if long_ else (lambda p: favourable <= p)
        if pos["stop"] and hit(pos["stop"]):
            close_position(con, bot, pos["stop"], slip, now, "stop-loss")
            return
        if hit(liq):   # only reachable if a stop was missing
            close_position(con, bot, liq, slip, now, "LIQUIDATED")
            return
        if pos["tp"] and gain(pos["tp"]):
            close_position(con, bot, pos["tp"], slip, now, "take-profit")
            return


def validate(d, bid, ask, structure_low, structure_high, holding_side, min_rr):
    """Turn the model's perp answer into an executable decision with leverage that fits the stop."""
    act = str(d.get("action", "")).lower()
    act = {"buy": "long", "sell": "close"}.get(act, act)
    if act not in ("long", "short", "close", "hold"):
        return {"action": "hold", "reason": f"bad perp output: {str(d)[:200]}"}
    d = dict(d, action=act)
    if act in ("close", "hold"):
        if act == "close" and not holding_side:
            d["action"] = "hold"
        return d
    if holding_side:
        return dict(d, action="hold", blocked=f"already {holding_side}")
    long_ = act == "long"
    entry = ask if long_ else bid

    def num(v):
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else None
    stop, tp = num(d.get("stop_price")), num(d.get("take_profit_price"))
    if long_:
        if stop is None or stop >= entry:
            return dict(d, action="hold", blocked="long needs a stop below price")
        stop = min(stop, structure_low * 0.999)
        if tp is None or tp <= entry:
            return dict(d, action="hold", blocked="long needs a target above price")
    else:
        if stop is None or stop <= entry:
            return dict(d, action="hold", blocked="short needs a stop above price")
        stop = max(stop, structure_high * 1.001)
        if tp is None or tp >= entry:
            return dict(d, action="hold", blocked="short needs a target below price")
    risk = abs(entry - stop) / entry
    reward = abs(tp - entry) / entry
    cost = 2 * FEE + 0.0004
    rr = (reward - cost) / (risk + cost)
    d["rr_after_costs"] = round(rr, 2)
    if rr < min_rr:
        return dict(d, action="hold", blocked=f"reward:risk {rr:.2f} < {min_rr}")
    asked = d.get("leverage")
    asked = int(asked) if isinstance(asked, (int, float)) and asked >= 1 else 3
    lev = min(asked, max_leverage_for_stop(risk))
    if lev < asked:
        d["note"] = f"leverage {asked}x -> {lev}x so the stop ({risk * 100:.2f}%) fires before liquidation"
    size = d.get("size")
    d.update(leverage=lev, size=size if size in (0.1, 0.25, 0.5, 1.0, 1) else 0.25, stop=stop, tp=tp)
    return d
