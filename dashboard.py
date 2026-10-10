#!/usr/bin/env python3
"""Live btop-style dashboard for the paper-trading experiment.  Run ./watch, q or Ctrl+C to exit."""
import fcntl
import json
import select
import sqlite3
import sys
import termios
import threading
import time
import tty
from datetime import datetime, timezone

from rich import box
from rich.console import Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

import trader

BLOCKS = " ▁▂▃▄▅▆▇█"
SPARK = "▁▂▃▄▅▆▇█"
BOT_COLOR = {"haiku": "bright_cyan", "sonnet": "bright_magenta", "opus": "#ff875f", "aggro": "chartreuse1", "swing": "gold1",
             "multi": "#ff5fd7", "rotate": "#87d75f", "degen": "red1", "patient": "#5fd7ff",
             "range": "turquoise2", "grid": "#af87ff", "rule": "yellow",
             "hold": "dodger_blue1", "random": "grey62"}
GRADIENT = ["#5f87ff", "#5fafff", "#5fd7ff", "#5fffd7", "#87ff87", "#d7ff5f", "#ffd75f", "#ff875f"]
BORDER = "#5f5f87"
REFRESH_MARKET = 10


def panel(body, title, color="#87afff"):
    return Panel(body, title=f"[bold {color}]{title}[/]", title_align="left",
                 border_style=BORDER, box=box.ROUNDED, padding=(0, 1))


def pct(v, digits=2):
    color = "green3" if v > 0 else "red1" if v < 0 else "grey62"
    arrow = "▲" if v > 0 else "▼" if v < 0 else "•"
    return Text(f"{arrow} {v:+.{digits}f}%", style=color)


def spark(vals, n=24):
    vals = vals[-n:]
    if len(vals) < 2:
        return Text("·" * 3, style="grey42")
    lo, hi = min(vals), max(vals)
    span = hi - lo or 1
    color = "green3" if vals[-1] >= vals[0] else "red1"
    return Text("".join(SPARK[int((v - lo) / span * 7)] for v in vals), style=color)


def gauge(frac, width=18, left="green3", right="red1"):
    frac = min(max(frac, 0), 1)
    n = round(frac * width)
    t = Text("█" * n, style=left)
    t.append("█" * (width - n), style=right)
    return t


class Chart:
    """Filled area chart that stretches to the panel width, coloured by height like btop."""

    def __init__(self, vals, height):
        self.vals, self.height = vals, height

    def __rich_console__(self, console, options):
        width = max(options.max_width - 11, 10)
        vals = self.vals
        if len(vals) > width:
            step = len(vals) / width
            vals = [vals[min(len(vals) - 1, int((i + 1) * step) - 1)] for i in range(width)]
        if not vals:
            yield Text("waiting for data…", style="grey50")
            return
        lo, hi = min(vals), max(vals)
        span = hi - lo or 1
        levels = [(v - lo) / span * (self.height * 8 - 1) + 1 for v in vals]
        for row in range(self.height - 1, -1, -1):
            color = GRADIENT[int(row / max(self.height - 1, 1) * (len(GRADIENT) - 1))]
            line = Text()
            for lv in levels:
                fill = lv - row * 8
                line.append("█" if fill >= 8 else BLOCKS[int(fill)] if fill > 0 else " ", style=color)
            label = f"{hi:,.0f}" if row == self.height - 1 else f"{lo:,.0f}" if row == 0 else \
                f"{lo + span / 2:,.0f}" if row == self.height // 2 else ""
            line.append(f" {label:>9}", style="grey50")
            yield line
        axis = Text(f"-{len(self.vals) // 60}h", style="grey42")
        axis.append(" " * max(len(vals) - len(axis) - 3, 1) + "now", style="grey42")
        yield axis


class Market:
    """Background poller so the screen never freezes on a slow request."""

    def __init__(self):
        self.snap, self.error, self.at, self.prices = None, None, 0, {}
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while True:
            try:
                self.snap, self.error, self.at = trader.market_snapshot(), None, time.time()
                book = trader.get("ticker/bookTicker", symbols=json.dumps(trader.COINS, separators=(",", ":")))
                self.prices = {t["symbol"]: float(t["bidPrice"]) for t in book}
            except Exception as e:
                self.error = f"{type(e).__name__}"
            time.sleep(REFRESH_MARKET)


def tick_running():
    try:
        with open(trader.ROOT / "data" / "tick.lock", "a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fh, fcntl.LOCK_UN)
        return False
    except OSError:
        return True


def live_status(con):
    try:
        row = con.execute("SELECT v FROM live_state WHERE k='last'").fetchone()
        disabled = con.execute("SELECT v FROM live_state WHERE k='disabled'").fetchone()
    except sqlite3.Error:
        row = disabled = None
    if not row:
        return Text("○ real money off", style="grey50")
    last = json.loads(row[0])
    t = Text(f"● {last['mode']} {last['exchange']} ", style="bold green3" if last["mode"] == "REAL" else "bold #ffd75f")
    t.append(f"{last['equity']:.2f} €  ", style="bold white")
    t.append_text(pct((last["equity"] / last["start"] - 1) * 100))
    if disabled and json.loads(disabled[0]):
        t.append(" DISABLED", style="bold white on red3")
    return t


def header(snap, first_ts, err, last_ts, live_line):
    now = time.time()
    t = Text()
    t.append(" ◆ AI TRADER ", style="bold black on #87afff")
    t.append("  paper · BTCUSDT   ", style="grey62")
    if snap:
        f = snap["features"]
        t.append(f"BTC {f['price']:,.2f}  ", style="bold white")
        t.append_text(pct(f["ret_24h_pct"]))
        t.append(" 24h   ", style="grey50")
    if tick_running():
        t.append("● AI thinking…", style="bold bright_magenta blink")
    else:
        left = 900 - int(now) % 900
        t.append(f"next AI move {left // 60:02d}:{left % 60:02d}", style="bold bright_cyan")
    if snap:
        t.append(f"   session {snap['features']['session_utc']}", style="grey62")
    t.append("   ")
    t.append_text(live_line)
    if first_ts:
        t.append(f"   running {(now - first_ts) / 3600:.1f} h", style="grey50")
    if last_ts and now - last_ts > 20 * 60:
        t.append(f"   ⚠ bot stalled, last move {int((now - last_ts) / 60)}m ago", style="bold red1")
    if err:
        t.append(f"   ⚠ market offline ({err})", style="bold red1")
    t.append(f"   {datetime.now():%H:%M:%S}", style="grey50")
    return Panel(t, border_style=BORDER, box=box.ROUNDED, padding=(0, 0))


def bots_table(rows, prices, perps=None):
    perps = perps or {}
    tb = Table(box=box.SIMPLE_HEAD, expand=True, header_style="bold #87afff", pad_edge=False)
    for col, just in [("bot", "left"), ("equity", "right"), ("return", "right"), ("position", "left"),
                      ("trades", "right"), ("win", "right"), ("fees", "right"), ("maxDD", "right"),
                      ("equity trend", "left")]:
        tb.add_column(col, justify=just, no_wrap=True)
    best = max(rows, key=lambda n: rows[n]["ret"])
    for name, r in sorted(rows.items(), key=lambda kv: -kv[1]["ret"]):
        c = BOT_COLOR[name]
        label = Text("● ", style=c)
        label.append(name, style=f"bold {c}")
        if name == best and r["ret"] != 0:
            label.append(" ♛", style="gold1")
        price = prices.get(r["symbol"])
        if name in perps and price:
            p = perps[name]
            sign = 1 if p["side"] == "long" else -1
            pos = Text(f"{p['side'].upper()} x{p['lev']:g} {r['symbol'][:-4]} ",
                       style="bold green3" if sign > 0 else "bold red1")
            pos.append_text(pct(sign * (price / p["entry"] - 1) * p["lev"] * 100))
        elif r["qty"] > 0 and price:
            coin = "" if r["symbol"] == trader.SYMBOL else r["symbol"][:-4] + " "
            pos = Text(f"IN {coin}", style="bold green3")
            pos.append_text(pct((price / r["entry"] - 1) * 100))
        else:
            pos = Text("cash", style="grey50")
        win = f"{r['wins'] / r['trades'] * 100:.0f}%" if r["trades"] else "–"
        tb.add_row(label, f"{r['equity']:.3f}", pct(r["ret"]), pos, str(r["trades"]), win,
                   f"{r['fees']:.3f}", f"{r['dd']:.1f}%", spark(r["history"]))
    return tb


def flow_panel(f):
    tb = Table.grid(padding=(0, 1), expand=True)
    tb.add_column(style="grey70", no_wrap=True)
    tb.add_column(no_wrap=True)
    tb.add_column(justify="right", no_wrap=True)
    tb.add_row("buy/sell 15m", gauge(f["taker_buy_ratio_15m"]), f"{f['taker_buy_ratio_15m'] * 100:.0f}% buy")
    tb.add_row("buy/sell 1h", gauge(f["taker_buy_ratio_1h"]), f"{f['taker_buy_ratio_1h'] * 100:.0f}% buy")
    tb.add_row("order book", gauge((f["book_imbalance_top20"] + 1) / 2), f"{f['book_imbalance_top20']:+.2f}")
    vol = f["volume_15m_vs_4h_avg"]
    tb.add_row("volume", gauge(vol / 3, left="#ffd75f", right="grey23"), f"{vol:.2f}×")
    trades = f["trades_15m_vs_4h_avg"]
    tb.add_row("trades", gauge(trades / 3, left="#ffaf5f", right="grey23"), f"{trades:.2f}×")
    tb.add_row("vs VWAP 4h", pct(f["price_vs_vwap_4h_pct"], 3), "")
    tb.add_row("15m/1h/4h", Text.assemble(pct(f["ret_15m_pct"]), "  ", pct(f["ret_1h_pct"]), "  ",
                                              pct(f["ret_4h_pct"])), "")
    tb.add_row("volatility", Text(f"{f['volatility_1h_pct']:.2f}%", style="white"),
               Text(f"spread {f['spread_bps']:.1f}bp", style="grey50"))
    return tb


def gate_panel(rows, con):
    lines = []
    short = {"profit": "profit", ">hold": ">hold", ">rule": ">rule", ">random": ">rnd", "DD<=15%": "DD"}
    for name in trader.GATED_BOTS:
        checks = trader.gate(rows, name)
        ok_all = all(ok for *_, ok in checks)
        acts = dict(con.execute("SELECT side, COUNT(*) FROM trades WHERE bot=? GROUP BY side", (name,)).fetchall())
        acts["checks"] = con.execute("SELECT COUNT(*) FROM decisions WHERE bot=?", (name,)).fetchone()[0]
        err = trader.llm_errors(con, name)
        t = Text(f"{name:7}", style=f"bold {BOT_COLOR[name]}")
        t.append(" GO " if ok_all else " NOT YET ", style="bold black on green3" if ok_all else "bold white on red3")
        t.append_text(Text.assemble(("  ", ""), (str(acts["checks"]), "white"), (" chk  ", "grey50"),
                                    (f"{acts.get('buy', 0)}↑ ", "green3"), (f"{acts.get('sell', 0)}↓", "red1"),
                                    (f"  {err} err" if err else "", "bold red1")))
        lines.append(t)
        t = Text("  ")
        for label, _, ok in checks:
            label = short.get(label, label.replace(" trades", ""))
            t.append(("✓" if ok else "✗") + label + " ", style="green3" if ok else "grey50")
        lines.append(t)
    lines.append(Text("real money only after GO · 20 € max", style="grey42 italic"))
    return Group(*lines)


def log_panel(con, limit):
    tb = Table.grid(padding=(0, 1), expand=True)
    tb.add_column(style="grey50", no_wrap=True)
    tb.add_column(no_wrap=True)
    tb.add_column(no_wrap=True)
    tb.add_column(overflow="ellipsis", no_wrap=True, ratio=1)
    events = []
    for r in con.execute("SELECT ts, bot, action, detail FROM decisions WHERE bot IN (%s) ORDER BY id DESC LIMIT ?"
                         % ",".join("?" * len(trader.LLM_BOTS)), (*trader.LLM_BOTS, limit)):
        d = json.loads(r["detail"])
        setup = f"[{d['setup']}] " if d.get("setup") and d.get("setup") != "none" else ""
        if r["action"] in ("buy", "sell") and d.get("symbol") and d["symbol"] != trader.SYMBOL:
            setup = d["symbol"][:-4] + " " + setup
        events.append((r["ts"], r["bot"], r["action"], setup + d.get("reason", ""), d.get("blocked")))
    for r in con.execute("SELECT ts, bot, side, price, pnl, reason, symbol FROM trades WHERE bot NOT IN (%s) "
                         "ORDER BY id DESC LIMIT ?" % ",".join("?" * len(trader.LLM_BOTS)),
                         (*trader.LLM_BOTS, limit)):
        coin = "" if r["symbol"] == trader.SYMBOL else r["symbol"][:-4] + " "
        note = f"{coin}@ {r['price']:,.6g}" + (f"  pnl {r['pnl']:+.3f}" if r["side"] == "sell" else "") + f"  {r['reason']}"
        events.append((r["ts"], r["bot"], r["side"], note, None))
    style = {"buy": "bold green3", "sell": "bold red1", "hold": "grey50", "long": "bold green3",
             "short": "bold red1", "close": "bold yellow", "cover": "bold yellow"}
    for ts, bot, action, reason, blocked in sorted(events, reverse=True)[:limit]:
        tb.add_row(datetime.fromtimestamp(ts).strftime("%d %H:%M"), Text(bot, style=BOT_COLOR[bot]),
                   Text(action.upper(), style=style.get(action, "white")),
                   Text(reason + (f"  [blocked: {blocked}]" if blocked else ""), style="grey85"))
    if not events:
        tb.add_row("", "", "", Text("no moves yet — first AI move at the next quarter hour", style="grey50"))
    return tb


def read_db():
    con = sqlite3.connect(f"file:{trader.DB}?mode=ro", uri=True, timeout=5)
    con.row_factory = sqlite3.Row
    return con


def read_perps(con):
    try:
        return {r["bot"]: dict(r) for r in con.execute("SELECT * FROM perp_pos")}
    except sqlite3.Error:
        return {}


def render(market, size):
    con = read_db()
    snap = market.snap
    first, last = con.execute("SELECT MIN(ts), MAX(ts) FROM equity").fetchone()
    prices = dict(getattr(market, "prices", {}) or {})
    if snap:
        prices.setdefault(trader.SYMBOL, snap["bid"])
    rows = trader.bot_stats(con, prices or None)
    price = snap["features"]["price"] if snap else None
    chart_h = max(5, min(12, size.height - 26))

    closes = [float(k[4]) for k in snap["candles"]] if snap else []
    gate_h = 2 * len(trader.GATED_BOTS) + 3
    chart = panel(Chart(closes, chart_h), "BTC · last 4h · 1m candles")
    bots = panel(bots_table(rows, prices, read_perps(con)), "bots · paper money")
    flow = panel(flow_panel(snap["features"]) if snap else Text("loading…"), "order flow · live")
    gates = panel(gate_panel(rows, con), "go / no-go for real money", "#ffd75f")

    root = Layout()
    root.split_column(Layout(header(snap, first, market.error, last, live_status(con)), size=3), Layout(name="body"))
    if size.width < 140:  # laptop-sized terminal: one column, flow and gate side by side
        chart_h = max(4, min(8, size.height - 34))
        chart = panel(Chart(closes, chart_h), "BTC · last 4h · 1m candles")
        mid = Layout(size=max(10, gate_h))
        mid.split_row(Layout(flow, ratio=3), Layout(gates, ratio=2))
        root["body"].split_column(
            Layout(chart, size=chart_h + 3), Layout(bots, size=len(rows) + 5), mid,
            Layout(panel(log_panel(con, max(size.height - chart_h - len(rows) - 23, 3)), "moves & AI reasoning")))
        con.close()
        return root
    root["body"].split_row(Layout(name="left", ratio=3), Layout(name="right", ratio=2))
    root["left"].split_column(
        Layout(chart, size=chart_h + 3),
        Layout(bots, size=len(rows) + 5),
        Layout(panel(log_panel(con, max(size.height - chart_h - len(rows) - 14, 4)), "moves & AI reasoning")),
    )
    root["right"].split_column(
        Layout(flow, size=10),
        Layout(gates, size=gate_h),
        Layout(panel(Text.from_markup(
            "[grey62]haiku sonnet opus[/] Claude, trader playbook\n"
            "[grey62]multi[/]  Sonnet, 7 coins, picks the best\n"
            "[grey62]rotate[/] strongest coin, no AI\n"
            "[grey62]patient[/] Sonnet picks, holds like rotate\n"
            "[red1]degen[/]  Opus, long/short x10, PAPER ONLY\n"
            "[grey62]swing[/]  Opus, every 4 h, multi-day\n"
            "[grey62]range[/]  dip under VWAP -> VWAP, no AI\n"
            "[grey62]grid[/]   buy every -1%, sell +1%, no AI\n"
            "[grey62]rule[/]   fixed rule, no AI\n"
            "[grey62]hold[/]   just holds BTC = the market itself\n"
            "[grey62]random[/] coin flips\n\n"
            f"[grey50]fees {trader.FEE * 100:g}%/side (EU exchange) · stops on 1m candles\n"
            "q or Ctrl+C to exit[/]"), "legend", "grey62")),
    )
    con.close()
    return root


def main():
    market = Market()
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd) if sys.stdin.isatty() else None
    try:
        if old:
            tty.setcbreak(fd)
        with Live(screen=True, auto_refresh=False) as live:
            while True:
                try:
                    live.update(render(market, live.console.size), refresh=True)
                except sqlite3.Error:
                    pass  # a tick is mid-write: keep the last frame, retry next second
                if old and select.select([sys.stdin], [], [], 1)[0]:
                    if sys.stdin.read(1).lower() == "q":
                        break
                elif not old:
                    time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        if old:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)


if __name__ == "__main__":
    main()
