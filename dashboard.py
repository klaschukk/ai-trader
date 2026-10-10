#!/usr/bin/env python3
"""Live terminal dashboard for the paper-trading experiment.  Run ./watch

Keys:  1 overview · 2 analysis · 3 closed trades · 4 AI reasoning · c next coin on the chart · q quit
"""
import fcntl
import json
import select
import sqlite3
import sys
import termios
import threading
import time
import tty
from datetime import datetime

from rich import box
from rich.console import Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

import analysis
import trader

BLOCKS = " ▁▂▃▄▅▆▇█"
SPARK = "▁▂▃▄▅▆▇█"
BOT_COLOR = {"sonnet": "bright_magenta", "opus": "#ff875f", "swing": "gold1", "multi": "#ff5fd7",
             "patient": "#5fd7ff", "degen": "red1", "rotate": "#87d75f", "unproven": "#d7af87", "range": "turquoise2", "grid": "#af87ff",
             "rule": "yellow", "hold": "dodger_blue1", "random": "grey62", "haiku": "bright_cyan",
             "aggro": "chartreuse1"}
GRADIENT = ["#5f87ff", "#5fafff", "#5fd7ff", "#5fffd7", "#87ff87", "#d7ff5f", "#ffd75f", "#ff875f"]
BORDER = "#5f5f87"
ACCENT = "#87afff"
REFRESH_MARKET = 10
VIEWS = {"1": "overview", "2": "analysis", "3": "trades", "4": "AI reasoning"}
SIDE_STYLE = {"buy": "bold green3", "sell": "bold red1", "short": "bold red1", "cover": "bold yellow",
              "long": "bold green3", "close": "bold yellow", "hold": "grey50"}


# ---------------------------------------------------------------- small renderables

def panel(body, title, color=ACCENT):
    return Panel(body, title=f"[bold {color}]{title}[/]", title_align="left",
                 border_style=BORDER, box=box.ROUNDED, padding=(0, 1))


def pct(v, digits=2, arrow=True):
    color = "green3" if v > 0 else "red1" if v < 0 else "grey62"
    mark = ("▲ " if v > 0 else "▼ " if v < 0 else "• ") if arrow else ""
    return Text(f"{mark}{v:+.{digits}f}%", style=color)


def opt(v, spec="+.2f", unit="%", good=None):
    """Optional number: '–' when there is nothing to show; coloured when `good` says which sign is good."""
    if v is None:
        return Text("–", style="grey42")
    style = "white" if good is None else ("green3" if (v > 0) == good and v != 0 else "red1" if v != 0 else "grey62")
    return Text(format(v, spec) + unit, style=style)


def coin(symbol):
    return symbol[:-4] if symbol.endswith("USDT") else symbol


def fmt_price(p):
    return f"{p:,.0f}" if p >= 1000 else f"{p:,.2f}" if p >= 10 else f"{p:.4f}" if p >= 0.1 else f"{p:.5f}"


def spark(vals, n=16):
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


class AreaChart:
    """Filled price chart that stretches to the panel width, coloured by height like btop."""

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
            label = fmt_price(hi) if row == self.height - 1 else fmt_price(lo) if row == 0 else \
                fmt_price(lo + span / 2) if row == self.height // 2 else ""
            line.append(f" {label:>9}", style="grey50")
            yield line
        axis = Text(f"-{len(self.vals) // 60}h", style="grey42")
        axis.append(" " * max(len(vals) - len(axis) - 3, 1) + "now", style="grey42")
        yield axis


class LineChart:
    """Several return-% curves on one braille canvas, so the bots can be compared over time."""
    DOTS = ((0x01, 0x02, 0x04, 0x40), (0x08, 0x10, 0x20, 0x80))

    def __init__(self, series, height):
        self.series, self.height = series, height     # {name: [(ts, value), ...]}, drawn in dict order

    def __rich_console__(self, console, options):
        cols, rows = max(options.max_width - 9, 20), self.height
        pts = [p for s in self.series.values() for p in s]
        if len(pts) < 2:
            yield Text("not enough history yet", style="grey50")
            return
        t0, t1 = min(p[0] for p in pts), max(p[0] for p in pts)
        lo, hi = min(min(p[1] for p in pts), 0), max(max(p[1] for p in pts), 0)
        pad = (hi - lo) * 0.05 or 1
        lo, hi = lo - pad, hi + pad
        w, h = cols * 2, rows * 4
        bits = [[0] * cols for _ in range(rows)]
        color = [[None] * cols for _ in range(rows)]

        def plot(x, y, style):
            if 0 <= x < w and 0 <= y < h:
                bits[y // 4][x // 2] |= self.DOTS[x % 2][y % 4]
                color[y // 4][x // 2] = style

        def to_xy(ts, v):
            return (int((ts - t0) / max(t1 - t0, 1) * (w - 1)), int((hi - v) / (hi - lo) * (h - 1)))

        zero_y = to_xy(t0, 0)[1]
        for x in range(0, w, 3):
            plot(x, zero_y, "grey35")
        for name, s in self.series.items():
            style = BOT_COLOR.get(name, "white")
            prev = None
            for ts, v in s:
                x, y = to_xy(ts, v)
                if prev:
                    steps = max(abs(x - prev[0]), abs(y - prev[1]), 1)
                    for i in range(steps + 1):
                        plot(prev[0] + (x - prev[0]) * i // steps, prev[1] + (y - prev[1]) * i // steps, style)
                prev = (x, y)
        zero_row = zero_y // 4
        for r in range(rows):
            line = Text()
            for c in range(cols):
                line.append(chr(0x2800 + bits[r][c]) if bits[r][c] else " ", style=color[r][c] or "")
            label = f"{hi:+.1f}%" if r == 0 else f"{lo:+.1f}%" if r == rows - 1 else "0%" if r == zero_row else ""
            line.append(f" {label:>7}", style="grey50")
            yield line
        days = (t1 - t0) / 86400
        axis = Text(f"-{days:.1f}d", style="grey42")
        axis.append(" " * max(cols - len(axis) - 3, 1) + "now", style="grey42")
        yield axis


# ---------------------------------------------------------------- data

class Market:
    """Background poller so the screen never freezes on a slow request."""

    def __init__(self):
        self.coin = trader.SYMBOL
        self.snap, self.error, self.prices, self.day = None, None, {}, {}
        self.wake = threading.Event()
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while True:
            try:
                want = self.coin
                snap = trader.market_snapshot(want)
                tick = trader.get("ticker/24hr", symbols=json.dumps(trader.COINS, separators=(",", ":")))
                self.prices = {t["symbol"]: float(t["bidPrice"]) for t in tick}
                self.day = {t["symbol"]: float(t["priceChangePercent"]) for t in tick}
                if want == self.coin:
                    self.snap = snap
                self.error = None
            except Exception as e:
                self.error = type(e).__name__
            self.wake.wait(REFRESH_MARKET)
            self.wake.clear()

    def next_coin(self):
        self.coin = trader.COINS[(trader.COINS.index(self.coin) + 1) % len(trader.COINS)]
        self.snap = None
        self.wake.set()


def read_db():
    con = sqlite3.connect(f"file:{trader.DB}?mode=ro", uri=True, timeout=5)
    con.row_factory = sqlite3.Row
    return con


def read_perps(con):
    try:
        return {r["bot"]: dict(r) for r in con.execute("SELECT * FROM perp_pos")}
    except sqlite3.Error:
        return {}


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


def positions(con, prices, perps):
    """Every open position with live profit, for the overview."""
    out = []
    for b in con.execute("SELECT * FROM bots WHERE qty != 0"):
        if b["name"] not in trader.BOTS:
            continue
        price = prices.get(b["symbol"])
        if not price:
            continue
        p = perps.get(b["name"])
        if p:
            sign = 1 if p["side"] == "long" else -1
            eur = sign * p["qty"] * (price - p["entry"])
            ret = sign * (price / p["entry"] - 1) * p["lev"] * 100
            side = f"{p['side'].upper()} x{p['lev']:g}"
            entry = p["entry"]
        else:
            eur = b["qty"] * (price - b["entry"])
            ret = (price / b["entry"] - 1) * 100
            side, entry = "LONG", b["entry"]
        out.append({"bot": b["name"], "symbol": b["symbol"], "side": side, "entry": entry, "price": price,
                    "stop": b["stop"], "tp": b["tp"], "eur": eur, "ret": ret,
                    "hours": (time.time() - b["entry_ts"]) / 3600 if b["entry_ts"] else None})
    return sorted(out, key=lambda x: -x["ret"])


# ---------------------------------------------------------------- panels

def header(market, con, first_ts, last_ts):
    now = time.time()
    t = Text()
    t.append(" ◆ AI TRADER ", style=f"bold black on {ACCENT}")
    t.append("  paper   ", style="grey62")
    sym = market.coin
    if market.prices.get(sym):
        t.append(f"{coin(sym)} {fmt_price(market.prices[sym])}  ", style="bold white")
        t.append_text(pct(market.day.get(sym, 0)))
        t.append(" 24h   ", style="grey50")
    if tick_running():
        t.append("● AI thinking…", style="bold bright_magenta blink")
    else:
        left = 900 - int(now) % 900
        t.append(f"next move {left // 60:02d}:{left % 60:02d}", style="bold bright_cyan")
    t.append("   ")
    t.append_text(live_status(con))
    if first_ts:
        t.append(f"   running {(now - first_ts) / 86400:.1f} d", style="grey50")
    if last_ts and now - last_ts > 20 * 60:
        t.append(f"   ⚠ bot stalled, last move {int((now - last_ts) / 60)}m ago", style="bold red1")
    if market.error:
        t.append(f"   ⚠ market offline ({market.error})", style="bold red1")
    t.append(f"   {datetime.now():%H:%M:%S}", style="grey50")
    return Panel(t, border_style=BORDER, box=box.ROUNDED, padding=(0, 0))


def footer(view, market):
    t = Text(" ")
    for key, name in VIEWS.items():
        active = name == view
        t.append(f" {key} {name} ", style=f"bold black on {ACCENT}" if active else "grey62")
        t.append(" ")
    t.append(f"  c coin: {coin(market.coin)}   q quit", style="grey50")
    return t


def bots_table(rows, pos, wide):
    tb = Table(box=box.SIMPLE_HEAD, expand=True, header_style=f"bold {ACCENT}", pad_edge=False)
    cols = [("bot", "left"), ("type", "left"), ("equity", "right"), ("return", "right"), ("€", "right"),
            ("position", "left"), ("trades", "right"), ("win", "right"), ("maxDD", "right")]
    if wide:
        cols[8:8] = [("fees", "right")]
        cols.append(("trend", "left"))
    for name, just in cols:
        tb.add_column(name, justify=just, no_wrap=True)
    by_bot = {p["bot"]: p for p in pos}
    leader = rows[0]["bot"] if rows and rows[0]["net_pct"] > 0 else None
    for r in rows:
        c = BOT_COLOR.get(r["bot"], "white")
        dim = "grey42" if r["paused"] else None
        label = Text("● ", style=dim or c)
        label.append(r["bot"], style=dim or f"bold {c}")
        if r["bot"] == leader:
            label.append(" ♛", style="gold1")
        p = by_bot.get(r["bot"])
        if r["paused"]:
            position = Text("paused", style="grey42")
        elif p:
            position = Text(f"{p['side']} {coin(p['symbol'])} ",
                            style="bold red1" if p["side"].startswith("SHORT") else "bold green3")
            position.append_text(pct(p["ret"], arrow=False))
        else:
            position = Text("cash", style="grey50")
        kind = Text(r["kind"] + (" paper" if r["paper_only"] else ""),
                    style=dim or ("white" if r["kind"] == "AI" else "grey62"))
        money = "green3" if r["net_eur"] > 0 else "red1" if r["net_eur"] < 0 else "grey62"
        cells = [label, kind, Text(f"{r['equity']:.2f}", style=dim or "white"),
                 pct(r["net_pct"]) if not dim else Text(f"{r['net_pct']:+.2f}%", style=dim),
                 Text(f"{r['net_eur']:+.2f}", style=dim or money),
                 position, Text(str(r["trades"]), style=dim or "white"),
                 opt(r["win_rate"], ".0f"), Text(f"{r['max_dd']:.1f}%", style=dim or "white")]
        if wide:
            cells[8:8] = [Text(f"{r['fees_pct']:.2f}%", style=dim or "white")]
            cells.append(spark(r["history"]))
        tb.add_row(*cells)
    return tb


def coins_panel(market, pos):
    tb = Table.grid(padding=(0, 1), expand=True)
    for just in ("left", "right", "right", "left"):
        tb.add_column(justify=just, no_wrap=True)
    holders = {}
    for p in pos:
        holders.setdefault(p["symbol"], []).append(p)
    for sym in trader.COINS:
        price = market.prices.get(sym)
        name = Text(("▶ " if sym == market.coin else "  ") + coin(sym),
                    style="bold white" if sym == market.coin else "grey70")
        who = Text()
        for p in holders.get(sym, []):
            who.append(("▼" if p["side"].startswith("SHORT") else "▲") + p["bot"] + " ",
                       style=BOT_COLOR.get(p["bot"], "white"))
        tb.add_row(name, fmt_price(price) if price else "…", pct(market.day.get(sym, 0), arrow=False), who)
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
    tb.add_row("vs VWAP 4h", pct(f["price_vs_vwap_4h_pct"], 3), "")
    tb.add_row("15m/1h/4h", Text.assemble(pct(f["ret_15m_pct"], arrow=False), "  ", pct(f["ret_1h_pct"], arrow=False),
                                          "  ", pct(f["ret_4h_pct"], arrow=False)), "")
    return tb


def positions_panel(pos):
    if not pos:
        return Text("everyone is in cash", style="grey50")
    tb = Table.grid(padding=(0, 1), expand=True)
    for just in ("left", "left", "right", "right", "right", "right"):
        tb.add_column(justify=just, no_wrap=True)
    tb.add_row(*[Text(h, style=f"bold {ACCENT}") for h in ("bot", "position", "entry", "stop", "target", "P&L")])
    for p in pos:
        side = Text(f"{p['side']} {coin(p['symbol'])}",
                    style="bold red1" if p["side"].startswith("SHORT") else "bold green3")
        pl = pct(p["ret"], arrow=False)
        pl.append(f" {p['eur']:+.2f}€", style="grey70")
        tb.add_row(Text(p["bot"], style=BOT_COLOR.get(p["bot"], "white")), side, fmt_price(p["entry"]),
                   fmt_price(p["stop"]) if p["stop"] else "–",
                   fmt_price(p["tp"]) if p["tp"] else "–", pl)
    return tb


def events_panel(con, limit):
    tb = Table.grid(padding=(0, 1), expand=True)
    for _ in range(4):
        tb.add_column(no_wrap=True)
    tb.add_column(overflow="ellipsis", no_wrap=True, ratio=1)
    rows = con.execute("SELECT ts, bot, side, price, pnl, reason, symbol FROM trades ORDER BY id DESC LIMIT ?",
                       (limit,)).fetchall()
    for r in rows:
        if r["bot"] not in BOT_COLOR:
            continue
        note = Text(f"@ {fmt_price(r['price'])}  ", style="grey70")
        if r["side"] in ("sell", "cover"):
            note.append(f"{r['pnl']:+.2f}€  ", style="green3" if r["pnl"] > 0 else "red1")
        note.append(r["reason"], style="grey62")
        tb.add_row(Text(datetime.fromtimestamp(r["ts"]).strftime("%d %H:%M"), style="grey50"),
                   Text(r["bot"], style=BOT_COLOR[r["bot"]]),
                   Text(r["side"].upper(), style=SIDE_STYLE.get(r["side"], "white")),
                   Text(coin(r["symbol"]), style="white"), note)
    if not rows:
        tb.add_row("", "", "", "", Text("no trades yet", style="grey50"))
    return tb


def analysis_table(rows):
    tb = Table(box=box.SIMPLE_HEAD, expand=True, header_style=f"bold {ACCENT}", pad_edge=False)
    for name, just in [("bot", "left"), ("net", "right"), ("gross", "right"), ("fees", "right"),
                       ("n", "right"), ("win", "right"), ("avg win", "right"), ("avg loss", "right"),
                       ("per trade", "right"), ("hold", "right"), ("in mkt", "right"), ("maxDD", "right"),
                       ("exits", "left")]:
        tb.add_column(name, justify=just, no_wrap=True)
    for r in rows:
        c = BOT_COLOR.get(r["bot"], "white")
        label = Text("● ", style=c)
        label.append(r["bot"], style=f"bold {c}")
        label.append(" paused" if r["paused"] else " paper" if r["paper_only"] else "", style="grey42")
        ends = Text()
        for kind, mark, style in (("target", "✓", "green3"), ("stop", "✗", "red1"), ("decision", "·", "grey70"),
                                  ("liquidated", "☠", "bold red1")):
            if r["exits"].get(kind):
                ends.append(f"{mark}{r['exits'][kind]} ", style=style)
        tb.add_row(label, pct(r["net_pct"], arrow=False), opt(r["gross_pct"], good=True),
                   Text(f"-{r['fees_pct']:.2f}%", style="red1" if r["fees_pct"] > 1 else "grey70"),
                   str(r["trades"]), opt(r["win_rate"], ".0f"), opt(r["avg_win"], good=True),
                   opt(r["avg_loss"], good=True), opt(r["expectancy"], "+.3f", good=True),
                   opt(r["avg_hours"], ".1f", "h"), opt(r["in_market_pct"], ".0f"), f"{r['max_dd']:.1f}%", ends)
    return tb


def equity_series(con, rows):
    series = {}
    order = sorted((r for r in rows if r["bot"] != "random"), key=lambda r: (r["kind"] == "AI", r["bot"] == "rotate"))
    for r in order:
        pts = [(ts, (eq / r["start"] - 1) * 100) for ts, eq in
               con.execute("SELECT ts, equity FROM equity WHERE bot=? ORDER BY ts", (r["bot"],))]
        if len(pts) > 1:
            series[r["bot"]] = pts
    return series


def chart_legend(rows):
    t = Text()
    for r in rows:
        if r["bot"] != "random":
            t.append("━ ", style=BOT_COLOR.get(r["bot"], "white"))
            t.append(f"{r['bot']} {r['net_pct']:+.1f}%   ", style="grey70")
    t.append("(random is off the scale)", style="grey42")
    return t


def trades_table(con, limit):
    trips = sorted((t for b in trader.BOTS for t in analysis.round_trips(con, b)), key=lambda t: -t["t_out"])[:limit]
    tb = Table(box=box.SIMPLE_HEAD, expand=True, header_style=f"bold {ACCENT}", pad_edge=False)
    for name, just in [("closed", "left"), ("bot", "left"), ("trade", "left"), ("entry", "right"), ("exit", "right"),
                       ("price move", "right"), ("held", "right"), ("result", "right"), ("account", "right"),
                       ("ended by", "left"), ("why it entered", "left")]:
        tb.add_column(name, justify=just, no_wrap=True, overflow="ellipsis",
                      ratio=1 if name == "why it entered" else None)
    for t in trips:
        side = f"{t['side'].upper()}{' x%g' % t['lev'] if t['lev'] != 1 else ''} {coin(t['symbol'])}"
        end_style = {"target": "green3", "stop": "red1", "liquidated": "bold red1"}.get(t["exit"], "grey70")
        tb.add_row(Text(datetime.fromtimestamp(t["t_out"]).strftime("%d %H:%M"), style="grey50"),
                   Text(t["bot"], style=BOT_COLOR.get(t["bot"], "white")),
                   Text(side, style="red1" if t["side"] == "short" else "green3"),
                   fmt_price(t["p_in"]), fmt_price(t["p_out"]), pct(t["move_pct"], arrow=False),
                   f"{t['hours']:.1f}h", Text(f"{t['pnl']:+.2f}€", style="green3" if t["pnl"] > 0 else "red1"),
                   pct(t["pnl_acct_pct"], arrow=False), Text(t["exit"], style=end_style),
                   Text(t["why_in"], style="grey62"))
    if not trips:
        tb.add_row("", "", Text("no closed trades yet", style="grey50"), "", "", "", "", "", "", "", "")
    return tb


def thoughts_panels(con):
    active = [b for b in trader.LLM_BOTS if b not in trader.PAUSED_BOTS]
    out = []
    for bot in active:
        r = con.execute("SELECT ts, action, detail FROM decisions WHERE bot=? ORDER BY id DESC LIMIT 1",
                        (bot,)).fetchone()
        if not r:
            out.append(panel(Text("no decisions yet", style="grey50"), bot, BOT_COLOR.get(bot, ACCENT)))
            continue
        d = json.loads(r["detail"])
        body = Text()
        body.append(datetime.fromtimestamp(r["ts"]).strftime("%d %H:%M  "), style="grey50")
        body.append(r["action"].upper(), style=SIDE_STYLE.get(r["action"], "white"))
        holding = con.execute("SELECT qty FROM bots WHERE name=?", (bot,)).fetchone()["qty"] != 0
        if d.get("symbol") and (holding or r["action"] != "hold"):
            body.append(f"  {coin(d['symbol'])}", style="bold white")
        if d.get("setup") and d["setup"] != "none":
            body.append(f"  [{d['setup']}]", style="grey70")
        if d.get("confidence") is not None:
            body.append(f"  confidence {d['confidence']}", style="grey50")
        if d.get("blocked"):
            body.append(f"  blocked by code: {d['blocked']}", style="bold yellow")
        body.append("\n")
        body.append(d.get("analysis") or d.get("reason", ""), style="grey85")
        if d.get("plan"):
            body.append("\nplan: ", style=f"bold {ACCENT}")
            body.append(d["plan"], style="grey85")
        if d.get("note"):
            body.append(f"\ncode: {d['note']}", style="yellow")
        out.append(panel(body, f"{bot} · {trader.LLM_BOTS[bot]}", BOT_COLOR.get(bot, ACCENT)))
    return out


# ---------------------------------------------------------------- views

def overview(root, market, con, rows, pos, size):
    snap = market.snap
    wide = size.width >= 125
    side_h = len(trader.COINS) + 2 + 8
    chart_h = max(4, min(side_h - 3 if wide else 8, size.height - len(rows) - 20))
    closes = [float(k[4]) for k in snap["candles"]] if snap else []
    chart = panel(AreaChart(closes, chart_h), f"{coin(market.coin)} · last 4h · 1m candles   (c = next coin)")
    if wide:
        top = Layout(size=chart_h + 3)
        side = Layout()
        side.split_column(
            Layout(panel(coins_panel(market, pos), "coins · 24h · who holds"), size=len(trader.COINS) + 2),
            Layout(panel(flow_panel(snap["features"]) if snap else Text("loading…"),
                         f"order flow · {coin(market.coin)}")))
        top.split_row(Layout(chart, ratio=3), Layout(side, ratio=2))
    else:
        top = Layout(chart, size=chart_h + 3)
    bottom = Layout()
    if wide:
        bottom.split_row(Layout(panel(events_panel(con, 40), "trades"), ratio=1),
                         Layout(panel(positions_panel(pos), "open positions · live"), ratio=1))
    else:
        bottom.split_column(Layout(panel(positions_panel(pos), "open positions · live"), size=max(len(pos), 1) + 3),
                            Layout(panel(events_panel(con, 40), "trades")))
    root.split_column(top, Layout(panel(bots_table(rows, pos, wide), "bots · paper money · % of each bot's start"),
                                  size=len(rows) + 5), bottom)


def analysis_view(root, con, rows, size):
    chart_h = max(5, min(12, size.height - len(rows) - 22))
    notes = Group(*[Text("• " + line, style="grey85") for line in analysis.takeaways(rows)])
    root.split_column(
        Layout(panel(Group(LineChart(equity_series(con, rows), chart_h), chart_legend(rows)),
                     "return % of every bot over time"), size=chart_h + 4),
        Layout(panel(analysis_table(rows), "where each result comes from · % of the bot's account · "
                     "gross = before fees · exits: ✓ target  ✗ stop  · own decision"),
               size=len(rows) + 5),
        Layout(panel(notes, "what the numbers say", "#ffd75f")))


def render(market, size, view="overview"):
    con = read_db()
    first, last = con.execute("SELECT MIN(ts), MAX(ts) FROM equity").fetchone()
    prices = dict(market.prices)
    if market.snap:
        prices.setdefault(market.snap["symbol"], market.snap["bid"])
    rows = analysis.bot_analysis(con, prices or None)
    stats = trader.bot_stats(con, prices or None)
    for r in rows:
        r["history"] = stats[r["bot"]]["history"]
    pos = positions(con, prices, read_perps(con))

    root = Layout()
    body = Layout(name="body")
    root.split_column(Layout(header(market, con, first, last), size=3), body, Layout(footer(view, market), size=1))
    if view == "analysis":
        analysis_view(body, con, rows, size)
    elif view == "trades":
        body.update(panel(trades_table(con, max(size.height - 9, 5)), "closed trades · newest first"))
    elif view == "AI reasoning":
        panels = thoughts_panels(con)
        if panels:
            body.split_column(*[Layout(p) for p in panels])
        else:
            body.update(Text("no active AI bots"))
    else:
        overview(body, market, con, rows, pos, size)
    con.close()
    return root


def main():
    market = Market()
    view = "overview"
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd) if sys.stdin.isatty() else None
    try:
        if old:
            tty.setcbreak(fd)
        with Live(screen=True, auto_refresh=False) as live:
            while True:
                try:
                    live.update(render(market, live.console.size, view), refresh=True)
                except sqlite3.Error:
                    pass  # a tick is mid-write: keep the last frame, retry next second
                if old and select.select([sys.stdin], [], [], 1)[0]:
                    key = sys.stdin.read(1).lower()
                    if key == "q":
                        break
                    if key in VIEWS:
                        view = VIEWS[key]
                    elif key == "c":
                        market.next_coin()
                elif not old:
                    time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        if old:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)


if __name__ == "__main__":
    main()
