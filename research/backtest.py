"""Research backtest engine (no AI, no network): spot, long-only, K equal slots, next-open execution.

Rules of the simulation, all pessimistic where a candle is ambiguous:
  - a signal read at the close of bar i is executed at the open of bar i+1 (never at the signal close);
  - stop and target are checked against the low/high of every bar from the entry bar on;
    both touched in one bar -> the stop is taken; a gap through the stop fills at the open, not at the stop;
    a gap through the target still fills at the target;
  - every side pays fee + slippage like trader.buy/trader.sell: a round trip costs ~0.54%;
  - a trailing stop moves only up and only from the next bar on;
  - a coin whose candles stop (delisted) is sold at its last close on the first missing bar;
  - limit entry (maker): the order rests at the signal close and fills only if the next bar trades
    strictly below it; otherwise there is no trade. No target is credited on the fill bar.
Signals are plain arrays [symbol, bar] computed by strategies.py from data up to and including that bar.
"""
import csv
import gzip
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "research"
FEE = 0.0025      # same as trader.FEE / trader.SLIP (checked in test_backtest.py)
SLIP = 0.0002
STEP_MS = {"1h": 3_600_000, "15m": 900_000, "1d": 86_400_000}
FIELDS = ("o", "h", "l", "c", "v", "qv", "tb")


class Market:
    """Candles of several symbols on one shared time grid; bars a symbol does not have are NaN."""

    def __init__(self, symbols, t, **arrays):
        self.symbols, self.t, self.memo = list(symbols), np.asarray(t, dtype=np.int64), {}
        for k in FIELDS:
            setattr(self, k, np.asarray(arrays[k], dtype=float))

    @property
    def n(self):
        return len(self.t)

    def cut(self, n):
        """The same market truncated to its first n bars (for no-look-ahead checks)."""
        return Market(self.symbols, self.t[:n], **{k: getattr(self, k)[:, :n] for k in FIELDS})

    def pick(self, symbols):
        idx = [self.symbols.index(s) for s in symbols]
        return Market(symbols, self.t, **{k: getattr(self, k)[idx] for k in FIELDS})


def load(symbols, interval, data=DATA):
    step = STEP_MS[interval]
    raw = {}
    for s in symbols:
        with gzip.open(data / f"{s}_{interval}.csv.gz", "rt") as f:
            rows = list(csv.reader(f))[1:]
        raw[s] = np.array([[float(x) for x in r] for r in rows])
    t0 = min(int(a[0, 0]) for a in raw.values())
    t1 = max(int(a[-1, 0]) for a in raw.values())
    t = np.arange(t0, t1 + step, step, dtype=np.int64)
    arr = {k: np.full((len(symbols), len(t)), np.nan) for k in FIELDS}
    for si, s in enumerate(symbols):
        a = raw[s]
        pos = ((a[:, 0] - t0) // step).astype(int)
        for k, col in zip(FIELDS, (1, 2, 3, 4, 5, 6, 8)):
            arr[k][si, pos] = a[:, col]
    return Market(symbols, t, **arr)


def _grid(x, shape):
    """Scalar or [symbol, bar] array -> list of lists, or None for 'not used'."""
    if x is None or (np.isscalar(x) and not x):
        return None
    return np.broadcast_to(np.asarray(x, dtype=float), shape).tolist()


def run(mkt, score, exit_sig=None, stop=0.0, tp=0.0, trail=None, slots=1,
        fee_in=FEE, fee_out=FEE, slip=SLIP, limit_entry=False):
    """score[s, i]: NaN = no entry, else the higher the better (free slots take the best coins not held).
    exit_sig[s, i]: True = sell at the next open. stop / tp: fraction of the entry price, read at the signal
    bar (0 = none). trail[s, i]: trailing distance in price units below the highest high since entry.
    Returns {"eq": equity per bar marked at the close, "held": share of slots in a position at each close,
    "trades": closed trades, "open": positions left}."""
    n_sym, n = mkt.c.shape
    O, H, L, C = mkt.o.tolist(), mkt.h.tolist(), mkt.l.tolist(), mkt.c.tolist()
    sc = np.where(np.isnan(score), -np.inf, score)
    k = min(n_sym, 2 * slots)
    top = np.argsort(-sc, axis=0, kind="stable")[:k]
    valid = np.isfinite(np.take_along_axis(sc, top, 0))
    any_cand = valid[0].tolist()
    cand, valid = top.T.tolist(), valid.T.tolist()
    X = None if exit_sig is None else np.asarray(exit_sig, dtype=bool).tolist()
    ST, TP, TR = _grid(stop, sc.shape), _grid(tp, sc.shape), _grid(trail, sc.shape)

    cash = [1.0 / slots] * slots
    pos = [None] * slots        # [sym, qty, fill, stop, tp, high, entry_bar, basis, last_close]
    trades, eq, held_frac = [], np.empty(n), np.empty(n)

    def close(k_, j, px, why):
        s, qty, fill, _, _, _, j0, basis, _ = pos[k_]
        got = qty * px * (1 - slip) * (1 - fee_out)
        trades.append({"symbol": mkt.symbols[s], "in": j0, "out": j, "entry": fill, "exit": px,
                       "ret": got / basis - 1, "why": why})
        cash[k_], pos[k_] = got, None

    for j in range(n):
        i = j - 1
        if i >= 0:
            if X is not None:
                for k_, p in enumerate(pos):
                    if p and X[p[0]][i] and O[p[0]][j] == O[p[0]][j]:
                        close(k_, j, O[p[0]][j], "signal")
            if any_cand[i]:
                held = {p[0] for p in pos if p}
                for s, ok in zip(cand[i], valid[i]):
                    if not ok or None not in pos:
                        break
                    px = O[s][j]
                    if s in held or px != px:
                        continue
                    if limit_entry:
                        fill = C[s][i]
                        if not L[s][j] < fill:
                            continue
                    else:
                        fill = px * (1 + slip)
                    k_ = pos.index(None)
                    st, tg = (ST[s][i] if ST else 0.0), (TP[s][i] if TP else 0.0)
                    pos[k_] = [s, cash[k_] * (1 - fee_in) / fill, fill, fill * (1 - st) if st else 0.0,
                               fill * (1 + tg) if tg else 0.0, fill, j, cash[k_], fill]
                    cash[k_] = 0.0
                    held.add(s)
        total = 0.0
        for k_, p in enumerate(pos):
            if p:
                s = p[0]
                lo, hi = L[s][j], H[s][j]
                if lo == lo:
                    if p[3] and lo <= p[3]:
                        close(k_, j, min(p[3], O[s][j]), "stop")
                    elif p[4] and hi >= p[4] and not (limit_entry and p[6] == j):
                        close(k_, j, p[4], "target")
                    else:
                        p[8] = C[s][j]
                        if TR:
                            p[5] = max(p[5], hi)
                            d = TR[s][j]
                            if d == d and p[5] - d > p[3]:
                                p[3] = p[5] - d
                else:                       # the coin has no candle any more (delisted): out at the last price
                    close(k_, j, p[8], "delisted")
            total += cash[k_] if pos[k_] is None else pos[k_][1] * pos[k_][8]
        eq[j] = total
        held_frac[j] = (slots - pos.count(None)) / slots
    left = [{"symbol": mkt.symbols[p[0]], "in": p[6], "entry": p[2]} for p in pos if p]
    return {"eq": eq, "held": held_frac, "trades": trades, "open": left}


def stats(res, a=0, b=None):
    """Result on bars [a, b): return from the close of bar a-1 to the close of bar b-1, trades opened inside."""
    eq = res["eq"]
    b = len(eq) if b is None else b
    base = eq[a - 1] if a > 0 else 1.0
    seg = np.concatenate(([base], eq[a:b]))
    dd = float(np.max(1 - seg / np.maximum.accumulate(seg)))
    tr = [x for x in res["trades"] if a <= x["in"] < b]
    wins = sum(1 for x in tr if x["ret"] > 0)
    return {"ret": float(seg[-1] / base - 1), "maxdd": dd, "trades": len(tr),
            "win": wins / len(tr) if tr else 0.0,
            "avg": float(np.mean([x["ret"] for x in tr])) if tr else 0.0}


def hold(mkt, symbol, fee=FEE, slip=SLIP):
    """Buy-and-hold equity of one symbol from the first bar it has, entry cost paid, marked at the close."""
    c = mkt.c[mkt.symbols.index(symbol)]
    first = int(np.argmax(~np.isnan(c)))
    eq = np.ones(mkt.n)
    eq[first:] = c[first:] / (mkt.o[mkt.symbols.index(symbol), first] * (1 + slip)) * (1 - fee)
    return {"eq": eq, "held": np.ones(mkt.n), "trades": [], "open": []}
