"""Signal builders for backtest.run. Every value at [symbol, bar] uses candles up to and including that bar.

Each builder returns the keyword arguments of backtest.run: score, exit_sig, stop, tp, trail, slots.
"""
import numpy as np


# ---- rolling helpers: 2-D [symbol, bar], NaN while a symbol has no data or the window is not full ----

def _suffix(fn, x, *more):
    """Apply fn to the part of each row that has data (candles are gap-free after a coin's first bar)."""
    out = np.full(x.shape, np.nan)
    for s in range(x.shape[0]):
        ok = ~np.isnan(x[s])
        if ok.any():
            f = int(np.argmax(ok))
            out[s, f:] = fn(x[s, f:], *[m[s, f:] for m in more])
    return out


def rsum(x, w):
    def fn(a):
        c = np.cumsum(np.concatenate(([0.0], a)))
        r = np.full(len(a), np.nan)
        if len(a) >= w:
            r[w - 1:] = c[w:] - c[:-w]
        return r
    return _suffix(fn, x)


def rmax(x, w):
    def fn(a):
        r = np.full(len(a), np.nan)
        if len(a) >= w:
            r[w - 1:] = np.lib.stride_tricks.sliding_window_view(a, w).max(axis=1)
        return r
    return _suffix(fn, x)


def rmin(x, w):
    return -rmax(-x, w)


def shift(x, k):
    """Value k bars ago."""
    out = np.full(x.shape, np.nan)
    out[:, k:] = x[:, :-k]
    return out


def ret(c, k):
    return c / shift(c, k) - 1


def ema(x, span):
    def fn(a):
        k, r = 2.0 / (span + 1), np.empty(len(a))
        e = a[0]
        for i, v in enumerate(a.tolist()):
            e += k * (v - e)
            r[i] = e
        r[:min(span, len(a))] = np.nan        # warm-up: not trusted until `span` bars exist
        return r
    return _suffix(fn, x)


def atr(mkt, w=14):
    pc = shift(mkt.c, 1)
    tr = np.fmax(mkt.h - mkt.l, np.fmax(np.abs(mkt.h - pc), np.abs(mkt.l - pc)))
    tr[np.isnan(pc)] = np.nan
    return rsum(tr, w) / w


def rsi(c, w=14):
    d = c - shift(c, 1)
    up, dn = rsum(np.where(d > 0, d, 0.0) + d * 0, w), rsum(np.where(d < 0, -d, 0.0) + d * 0, w)
    return 100 * up / (up + dn + 1e-12)


def nan_where(cond, x):
    return np.where(cond, x, np.nan)


# ---- I0: the live rotate bot, on 15m candles ----

def rotate(mkt, stop=0.02, tp=0.03, buyers=0.55, vol=1.3, vwap_bars=16, mom_bars=4):
    """trader.rotate_decision on 15m candles. The live bot builds the same features from 1m candles:
    last 15 minutes = the last 15m bar, 4h VWAP and 4h average volume = the last 16 bars."""
    f = rotate_features(mkt, vwap_bars, mom_bars)
    ok = (f["vs_vwap"] > 0) & (f["tbr"] > buyers) & (f["vol_ratio"] > vol) & (f["ret_15m"] > 0)
    return {"score": nan_where(ok, f["ret_1h"]), "exit_sig": f["vs_vwap"] < 0, "stop": stop, "tp": tp}


def rotate_features(mkt, vwap_bars=16, mom_bars=4):
    vsum = rsum(mkt.v, vwap_bars)
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"ret_15m": ret(mkt.c, 1), "ret_1h": ret(mkt.c, mom_bars),
                "vol_ratio": mkt.v / (vsum / vwap_bars),
                "tbr": np.where(mkt.v > 0, mkt.tb / mkt.v, 0.5),
                "vs_vwap": mkt.c / (rsum(mkt.qv, vwap_bars) / vsum) - 1}


# ---- shared pieces for the 1h families ----

def memo(mkt, key, fn):
    if key not in mkt.memo:
        mkt.memo[key] = fn()
    return mkt.memo[key]


def liquid(mkt, top=15, days=30):
    """Point-in-time universe: the `top` coins by quote volume over the previous `days` (1h bars);
    a coin needs `days` of history to qualify."""
    def fn():
        liq = rsum(mkt.qv, days * 24)
        x = np.where(np.isnan(liq), -np.inf, liq)
        rank = (-x).argsort(0, kind="stable").argsort(0, kind="stable")
        return (rank < top) & np.isfinite(x)
    return memo(mkt, ("liquid", top, days), fn)


def gate(mkt, mask=None, btc=0):
    """Entry permission [symbol, bar]: point-in-time universe and, if btc > 0, BTC above its EMA(btc)."""
    ok = np.ones(mkt.c.shape, dtype=bool) if mask is None else mask.copy()
    if btc:
        b = mkt.symbols.index("BTCUSDT")
        e = memo(mkt, ("ema", btc), lambda: ema(mkt.c, btc))[b]
        ok &= (mkt.c[b] > e)[None, :]
    return ok


def top_k(score, k):
    x = np.where(np.isnan(score), -np.inf, score)
    rank = (-x).argsort(0, kind="stable").argsort(0, kind="stable")
    return (rank < k) & np.isfinite(x)


# ---- I1 / I5: relative-strength rotation, rebalanced every `every` hours ----

def rs_rotation(mkt, look, every, slots=1, mask=None, btc=0):
    r = memo(mkt, ("ret", look), lambda: ret(mkt.c, look))
    reb = ((mkt.t // 3_600_000) % every == every - 1)[None, :]       # the bar that closes on the boundary
    score = nan_where((r > 0) & reb & gate(mkt, mask, btc), r)
    return {"score": score, "exit_sig": reb & ~top_k(score, slots), "slots": slots}


# ---- I2: time-series momentum: own return > 0 and price above its EMA; out under the EMA ----

def tsmom(mkt, look, span, slots=1, mask=None, btc=0):
    r = memo(mkt, ("ret", look), lambda: ret(mkt.c, look))
    e = memo(mkt, ("ema", span), lambda: ema(mkt.c, span))
    return {"score": nan_where((r > 0) & (mkt.c > e) & gate(mkt, mask, btc), r), "exit_sig": mkt.c < e,
            "slots": slots}


# ---- I4 / I6: Donchian breakout; exit under the channel middle, the half-length low, or an ATR trail ----

def donchian(mkt, n, exit_kind="mid", k=0.0, m=0.0, slots=1, mask=None, btc=0):
    up = memo(mkt, ("up", n), lambda: shift(rmax(mkt.h, n), 1))
    r = memo(mkt, ("ret", n), lambda: ret(mkt.c, n))
    out = {"score": nan_where((mkt.c > up) & gate(mkt, mask, btc), r), "slots": slots}
    if exit_kind == "mid":
        lo = memo(mkt, ("lo", n), lambda: shift(rmin(mkt.l, n), 1))
        out["exit_sig"] = mkt.c < (up + lo) / 2
    elif exit_kind == "half":
        out["exit_sig"] = mkt.c < memo(mkt, ("lo", n // 2), lambda: shift(rmin(mkt.l, n // 2), 1))
    else:                                   # "atr": initial stop k*ATR under the entry, trail m*ATR under the high
        a = memo(mkt, ("atr", 14), lambda: atr(mkt, 14))
        out["stop"], out["trail"] = k * a / mkt.c, m * a
    return out


# ---- I8 (control, not momentum): buy an hourly RSI dip inside an uptrend ----

def rsi_dip(mkt, low, high, k, span=800, slots=1, mask=None, btc=0):
    r = memo(mkt, ("rsi", 14), lambda: rsi(mkt.c, 14))
    e = memo(mkt, ("ema", span), lambda: ema(mkt.c, span))
    a = memo(mkt, ("atr", 14), lambda: atr(mkt, 14))
    return {"score": nan_where((r < low) & (mkt.c > e) & gate(mkt, mask, btc), -r), "exit_sig": r > high,
            "stop": k * a / mkt.c, "slots": slots}
