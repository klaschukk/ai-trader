"""Grid bot: profits from sideways chop, no LLM.

Levels sit at P0 * (1 + STEP)^k around the price at the first tick. When the price trades down to a level
that holds no lot, buy one lot there; each lot is sold one level higher. Fills are checked against every
1m candle since the last tick (sells first, pessimistic for buys in the same candle is not needed: a lot
bought in a candle can only sell on a later candle). It always keeps at least one lot (bought at market when
it holds none) so it also earns on the way up. No stop: in a downtrend it ends up holding lots.
"""
import math

STEP = 0.01      # 1% between levels: one round trip earns ~1% - 0.54% costs
LOT = 5.0        # USDT per lot (Binance minimum notional), so 20 USDT = 4 lots deep


def setup(con):
    con.executescript("""
    CREATE TABLE IF NOT EXISTS grid_lots(level INTEGER PRIMARY KEY, buy_px REAL, qty REAL, cost REAL, ts INTEGER);
    CREATE TABLE IF NOT EXISTS grid_state(k TEXT PRIMARY KEY, v REAL);
    """)


def level_price(p0, k):
    return p0 * (1 + STEP) ** k


def run(con, bot, candles, price, now, fee, slip, log_trade):
    """Process fills since the last tick. Returns a short status line."""
    setup(con)
    row = con.execute("SELECT v FROM grid_state WHERE k='p0'").fetchone()
    if row is None:
        con.execute("INSERT INTO grid_state VALUES('p0', ?)", (price,))
        return f"grid anchored at {price:.0f}, levels every {STEP * 100:g}%"
    p0 = row[0]
    cash = bot["cash"]
    since = bot["last_tick"] * 1000
    events = []
    prev_close = None
    for k1 in candles:
        if k1[0] < since:
            prev_close = float(k1[4])
            continue
        if prev_close is None:
            prev_close = float(k1[1])
        low, high = float(k1[3]), float(k1[2])
        for lot in con.execute("SELECT * FROM grid_lots").fetchall():
            target = level_price(p0, lot["level"] + 1)
            if high >= target and lot["ts"] * 1000 <= k1[0]:
                px = target * (1 - slip)
                gross = lot["qty"] * px
                net = gross - gross * fee
                cash += net
                con.execute("DELETE FROM grid_lots WHERE level=?", (lot["level"],))
                log_trade("sell", px, lot["qty"], gross * fee, cash, net - lot["cost"], f"grid level {lot['level'] + 1}")
                events.append(f"sold L{lot['level'] + 1}")
        # resting limit buys sit below the price: an empty level fills when the price comes down to it
        top = math.floor(math.log(prev_close / p0) / math.log(1 + STEP))
        bottom = math.ceil(math.log(low / p0) / math.log(1 + STEP))
        for k in range(top, bottom - 1, -1):
            lp = level_price(p0, k)
            if lp >= prev_close or lp < low or cash < LOT:
                continue
            if con.execute("SELECT 1 FROM grid_lots WHERE level=?", (k,)).fetchone():
                continue
            px = lp * (1 + slip)
            fee_cost = LOT * fee
            qty = (LOT - fee_cost) / px
            cash -= LOT
            con.execute("INSERT INTO grid_lots VALUES(?,?,?,?,?)", (k, px, qty, LOT, now))
            log_trade("buy", px, qty, fee_cost, cash, 0, f"grid level {k}")
            events.append(f"bought L{k}")
        prev_close = float(k1[4])
    # a grid always keeps at least one lot so it also earns when the price goes up; the market buy is filed
    # under a level whose sell target is a full step above the fill
    if not con.execute("SELECT 1 FROM grid_lots").fetchone() and cash >= LOT:
        px = price * (1 + slip)
        k = math.floor(math.log(px / p0) / math.log(1 + STEP))
        while level_price(p0, k + 1) < px * (1 + STEP * 0.75):
            k += 1
        fee_cost = LOT * fee
        qty = (LOT - fee_cost) / px
        cash -= LOT
        con.execute("INSERT INTO grid_lots VALUES(?,?,?,?,?)", (k, px, qty, LOT, now))
        log_trade("buy", px, qty, fee_cost, cash, 0, f"grid base lot, sells at {level_price(p0, k + 1):.0f}")
        events.append(f"base lot L{k}")
    lots = con.execute("SELECT COALESCE(SUM(qty),0), COALESCE(SUM(cost),0) FROM grid_lots").fetchone()
    qty, cost = lots[0], lots[1]
    con.execute("UPDATE bots SET cash=?, qty=?, entry=?, entry_ts=? WHERE name=?",
                (cash, qty, cost / qty if qty else 0, now if qty else 0, bot["name"]))
    n = con.execute("SELECT COUNT(*) FROM grid_lots").fetchone()[0]
    return (", ".join(events) if events else "no fills") + f" · {n} lots held"
