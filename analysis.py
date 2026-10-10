"""Trade analytics shared by the dashboard (views 2 and 3) and `trader.py analyze`."""
import re
import time

import trader


def exit_kind(reason):
    for key, kind in (("stop-loss", "stop"), ("take-profit", "target"), ("LIQUIDATED", "liquidated")):
        if key in reason:
            return kind
    return "decision"


def round_trips(con, bot):
    """Closed trades as entry/exit pairs (FIFO per coin). pnl is taken from the exit row: net of both fees."""
    start = con.execute("SELECT start FROM bots WHERE name=?", (bot,)).fetchone()
    start = start[0] if start else trader.START_CASH
    opens, out = {}, []
    for r in con.execute("SELECT * FROM trades WHERE bot=? ORDER BY id", (bot,)):
        if r["side"] in ("buy", "short"):
            opens.setdefault(r["symbol"], []).append(r)
        elif opens.get(r["symbol"]):
            e = opens[r["symbol"]].pop(0)
            lev = re.search(r"x(\d+(?:\.\d+)?)", e["reason"]) if e["side"] == "short" or "LONG x" in e["reason"] else None
            out.append({
                "bot": bot, "symbol": r["symbol"], "side": "short" if e["side"] == "short" else "long",
                "lev": float(lev.group(1)) if lev else 1.0,
                "t_in": e["ts"], "t_out": r["ts"], "hours": (r["ts"] - e["ts"]) / 3600,
                "p_in": e["price"], "p_out": r["price"],
                "move_pct": (r["price"] / e["price"] - 1) * 100,
                "pnl": r["pnl"], "pnl_acct_pct": r["pnl"] / start * 100,
                "fees": e["fee"] + r["fee"], "exit": exit_kind(r["reason"]), "why_in": e["reason"],
            })
    return out


def bot_analysis(con, prices=None):
    """One row per bot: where the result came from (edge vs fees), not just the result."""
    stats = trader.bot_stats(con, prices)
    now = time.time()
    rows = []
    for name, st in stats.items():
        rts = round_trips(con, name)
        wins = [t["pnl_acct_pct"] for t in rts if t["pnl"] > 0]
        losses = [t["pnl_acct_pct"] for t in rts if t["pnl"] <= 0]
        fees_pct = st["fees"] / st["start"] * 100
        first = con.execute("SELECT MIN(ts) FROM equity WHERE bot=?", (name,)).fetchone()[0] or now
        b = con.execute("SELECT qty, entry_ts FROM bots WHERE name=?", (name,)).fetchone()
        in_market = sum(t["hours"] for t in rts) * 3600 + ((now - b["entry_ts"]) if b["qty"] and b["entry_ts"] else 0)
        if name == "hold" and b["qty"]:
            in_market = now - first
        if name == "grid" and b["qty"]:   # lots overlap, so count from the oldest lot still held
            oldest = con.execute("SELECT MIN(ts) FROM grid_lots").fetchone()[0]
            in_market = sum(t["hours"] for t in rts) * 3600 + (now - oldest if oldest else 0)
        exits = {}
        for t in rts:
            exits[t["exit"]] = exits.get(t["exit"], 0) + 1
        rows.append({
            "bot": name, "start": st["start"], "equity": st["equity"], "net_pct": st["ret"],
            "net_eur": st["equity"] - st["start"], "fees_pct": fees_pct, "gross_pct": st["ret"] + fees_pct,
            "trades": len(rts), "wins": len(wins), "win_rate": len(wins) / len(rts) * 100 if rts else None,
            "avg_win": sum(wins) / len(wins) if wins else None,
            "avg_loss": sum(losses) / len(losses) if losses else None,
            "expectancy": sum(t["pnl_acct_pct"] for t in rts) / len(rts) if rts else None,
            "best": max((t["pnl_acct_pct"] for t in rts), default=None),
            "worst": min((t["pnl_acct_pct"] for t in rts), default=None),
            "avg_hours": sum(t["hours"] for t in rts) / len(rts) if rts else None,
            "in_market_pct": min(100.0, in_market / max(now - first, 1) * 100),
            "max_dd": st["dd"], "exits": exits, "days": (now - first) / 86400,
            "kind": ("AI" if name in trader.LLM_BOTS else "baseline" if name in ("hold", "random", "rule")
                     else "trend" if name in trader.UNPROVEN_BOTS else "rules"),
            "paused": name in trader.PAUSED_BOTS, "paper_only": name in trader.PERP_BOTS,
        })
    return sorted(rows, key=lambda r: -r["net_pct"])


def takeaways(rows):
    """Plain-language conclusions computed from the numbers, for the analysis view and the text report."""
    out = []
    traded = [r for r in rows if r["trades"] >= 3]
    hold = next((r for r in rows if r["bot"] == "hold"), None)
    plus = [r for r in rows if r["net_pct"] > 0.05]
    out.append(f"In profit: {', '.join(r['bot'] + ' ' + format(r['net_pct'], '+.2f') + '%' for r in plus) or 'nobody'}"
               + (f"   ·   market (hold): {hold['net_pct']:+.2f}%" if hold else ""))
    if traded:
        fee_killed = [r for r in traded if r["gross_pct"] > 0 >= r["net_pct"]]
        if fee_killed:
            out.append("Right before fees, wrong after: " + ", ".join(
                f"{r['bot']} ({r['gross_pct']:+.2f}% -> {r['net_pct']:+.2f}%)" for r in fee_killed))
        worst = max(traded, key=lambda r: r["fees_pct"])
        out.append(f"Most fees paid: {worst['bot']} {worst['fees_pct']:.2f}% of its account over {worst['trades']} trades")
        need = [r for r in traded if r["avg_win"] and r["avg_loss"]]
        for r in need[:4]:
            breakeven = -r["avg_loss"] / (r["avg_win"] - r["avg_loss"]) * 100
            out.append(f"{r['bot']}: wins {r['win_rate']:.0f}% of trades, needs {breakeven:.0f}% to break even "
                       f"(avg win {r['avg_win']:+.2f}%, avg loss {r['avg_loss']:+.2f}% of account)")
    small = [r["bot"] for r in rows if 0 < r["trades"] < 20]
    if small:
        out.append(f"Under 20 closed trades, so luck is not ruled out: {', '.join(small)}")
    return out


def text_report(con):
    rows = bot_analysis(con)

    def f(v, spec="+.2f", unit="%"):
        return "-" if v is None else format(v, spec) + unit
    print(f"{'bot':8}{'type':9}{'net':>8}{'gross':>8}{'fees':>7}{'trades':>7}{'win':>6}{'avg win':>9}{'avg loss':>9}"
          f"{'per trade':>10}{'in mkt':>7}{'maxDD':>7}  exits")
    for r in rows:
        tag = " (paused)" if r["paused"] else " (paper only)" if r["paper_only"] else ""
        print(f"{r['bot']:8}{r['kind']:9}{f(r['net_pct']):>8}{f(r['gross_pct']):>8}{f(r['fees_pct'], '.2f'):>7}"
              f"{r['trades']:>7}{f(r['win_rate'], '.0f'):>6}{f(r['avg_win']):>9}{f(r['avg_loss']):>9}"
              f"{f(r['expectancy'], '+.3f'):>10}{f(r['in_market_pct'], '.0f'):>7}{f(r['max_dd'], '.1f'):>7}  "
              + " ".join(f"{k}:{v}" for k, v in r["exits"].items()) + tag)
    print()
    for line in takeaways(rows):
        print(" -", line)
