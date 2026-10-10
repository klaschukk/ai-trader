"""Walk-forward check of the idea families against rotate and BTC hold (no AI, cached candles only).

  .venv/bin/python -m research.walkforward            # prints the tables, writes data/research/wf.json

Protocol, fixed before any result was seen:
  - 1h candles, 730 days. 21 folds: fit on 90 days, judge on the next 30, shift by 30. The 21 test windows
    tile the last 630 days and never overlap a window their parameters were picked on.
  - Inside a fold the variant with the highest net return on the fit window is taken, provided it made
    money there on at least 3 trades; otherwise the family sits in cash for that test window.
  - Every variant runs once over the whole history; a window's result is its equity change inside the
    window. Changing variant at a fold border pays one side (fee + slippage) for each position dropped or
    adopted.
  - Costs 0.25% + 0.02% per side everywhere (0.54% a round trip).
  - Main universe: the 7 live coins. Second: top 15 by 30-day volume at each moment out of the 28
    downloaded (those 28 were picked by today's volume, so that universe is survivor-biased).
"""
import itertools
import json

import numpy as np

from research import backtest as bt
from research import strategies as st

DAY = 86_400_000
N_FOLDS, FIT_DAYS, TEST_DAYS = 21, 90, 30
MIN_FIT_TRADES = 3
SIDE = bt.FEE + bt.SLIP


def folds(t_end, n=N_FOLDS, fit_days=FIT_DAYS, test_days=TEST_DAYS):
    """[(fit_start, test_start, test_end)] in ms; the last test window ends at t_end."""
    out = []
    for k in range(n):
        b = t_end - (n - 1 - k) * test_days * DAY
        out.append((b - (test_days + fit_days) * DAY, b - test_days * DAY, b))
    return out


def bar(mkt, t_ms):
    return int(np.searchsorted(mkt.t, t_ms))


def grid(**axes):
    keys = list(axes)
    return [dict(zip(keys, v)) for v in itertools.product(*axes.values())]


def families(slots=1):
    """name -> (builder, list of parameter dicts). btc = span of the BTC EMA on 1h bars (0 = no filter;
    200/800 = EMA50/EMA200 of the 4h chart)."""
    btc = [0, 200, 800]
    return {
        "I1 ротация по силе": (st.rs_rotation, grid(look=[24, 72, 168, 336], every=[24, 72, 168], btc=btc,
                                                      slots=[slots])),
        "I2 моментум + EMA": (st.tsmom, grid(look=[72, 168], span=[200, 400, 800], btc=btc, slots=[slots])),
        "I4 пробой Дончиана": (st.donchian, grid(n=[24, 72, 168, 336], exit_kind=["mid", "half"], btc=btc,
                                                    slots=[slots])),
        "I6 Дончиан + ATR-трейлинг": (st.donchian, grid(n=[24, 72, 168, 336], exit_kind=["atr"], k=[2.0, 3.0],
                                                           m=[3.0, 4.0], btc=btc, slots=[slots])),
        "I8 покупка просадки RSI": (st.rsi_dip, grid(low=[25, 30], high=[50, 55], k=[2.0, 3.0], btc=[0, 800],
                                                       slots=[slots])),
    }


def run_family(mkt, builder, params, mask=None, **engine):
    return [bt.run(mkt, **builder(mkt, mask=mask, **p), **engine) for p in params]


def window(res, mkt, t0, t1):
    return bt.stats(res, bar(mkt, t0), bar(mkt, t1))


def walk(mkt, results, params, fl, min_fit_trades=MIN_FIT_TRADES):
    """Stitch the out-of-sample windows of one family. Returns the summary and the per-fold rows."""
    eq, rows, prev, total_trades = [1.0], [], None, 0
    for fit0, test0, test1 in fl:
        fit = [window(r, mkt, fit0, test0) for r in results]
        best = max(range(len(results)), key=lambda i: fit[i]["ret"] if fit[i]["trades"] >= min_fit_trades else -9)
        pick = best if fit[best]["trades"] >= min_fit_trades and fit[best]["ret"] > 0 else None
        a, b = bar(mkt, test0), bar(mkt, test1)
        cost = 1.0
        if pick != prev:
            if prev is not None:
                cost *= 1 - SIDE * results[prev]["held"][a - 1]
            if pick is not None:
                cost *= 1 - SIDE * results[pick]["held"][a - 1]
        base = eq[-1] * cost
        if pick is None:
            seg, n_tr = np.ones(b - a), 0
        else:
            r = results[pick]
            seg = r["eq"][a:b] / r["eq"][a - 1]
            n_tr = sum(1 for t in r["trades"] if a <= t["in"] < b)
        start = eq[-1]
        eq += (base * seg).tolist()
        total_trades += n_tr
        rows.append({"pick": None if pick is None else params[pick], "fit": None if pick is None else fit[pick]["ret"],
                     "test": eq[-1] / start - 1, "trades": n_tr})
        prev = pick
    e = np.array(eq)
    return {"ret": float(e[-1] - 1), "maxdd": float(np.max(1 - e / np.maximum.accumulate(e))),
            "trades": total_trades, "pos_folds": sum(1 for r in rows if r["test"] > 0),
            "cash_folds": sum(1 for r in rows if r["pick"] is None), "eq": e.tolist()}, rows


def spread(mkt, results, fl):
    """No selection at all: every variant held through the whole out-of-sample span."""
    rets = [window(r, mkt, fl[0][1], fl[-1][2])["ret"] for r in results]
    return {"median": float(np.median(rets)), "best": float(max(rets)), "worst": float(min(rets)),
            "share_pos": float(np.mean([x > 0 for x in rets]))}


def benchmark(res, mkt, fl):
    per = [window(res, mkt, t0, t1) for _, t0, t1 in fl]
    whole = window(res, mkt, fl[0][1], fl[-1][2])
    a, b = bar(mkt, fl[0][1]), bar(mkt, fl[-1][2])
    return {"ret": whole["ret"], "maxdd": whole["maxdd"], "trades": whole["trades"],
            "pos_folds": sum(1 for p in per if p["ret"] > 0), "folds": [p["ret"] for p in per],
            "eq": (res["eq"][a - 1:b] / res["eq"][a - 1]).tolist()}


def line(name, s, extra=""):
    return (f"{name:34s} {s['ret'] * 100:+8.1f}%  просадка {s['maxdd'] * 100:5.1f}%  сделок {s['trades']:4d}  "
            f"отрезков в плюсе {s['pos_folds']:2d}/{s.get('n_folds', N_FOLDS)}{extra}")


def main():
    meta = json.loads((bt.DATA / "universe.json").read_text())
    live7 = meta["live7"]
    all28 = [s for s in meta["symbols"]]
    out = {"variants": 0}

    m15 = bt.load(live7, "15m")
    m7 = bt.load(live7, "1h")
    fl = folds(int(m7.t[-1]) + bt.STEP_MS["1h"])
    out["folds"] = [[int(x) for x in f] for f in fl]
    rot = benchmark(bt.run(m15, **st.rotate(m15)), m15, fl)
    btc = benchmark(bt.hold(m7, "BTCUSDT"), m7, fl)
    basket = [bt.hold(m7, s) for s in live7]
    ew = {"eq": np.mean([b["eq"] for b in basket], axis=0), "trades": [], "held": np.ones(m7.n)}
    ew = benchmark(ew, m7, fl)
    out["bench"] = {"rotate": rot, "btc_hold": btc, "basket_hold": ew}
    print(f"Проверочный период: последние {N_FOLDS * TEST_DAYS} дней, {N_FOLDS} отрезков по {TEST_DAYS} дней\n")
    print(line("rotate (15m, как в живом боте)", rot))
    print(line("держать BTC", btc))
    print(line("держать 7 монет поровну", ew))

    m28 = bt.load(all28, "1h")
    universes = {"7 монет": (m7, None), "топ-15 из 28": (m28, st.liquid(m28, 15, 30))}
    for uname, (mkt, mask) in universes.items():
        for slots in (1, 2):
            print(f"\n=== {uname}, позиций одновременно: {slots} ===")
            for fname, (builder, params) in families(slots).items():
                results = run_family(mkt, builder, params, mask)
                out["variants"] += len(params)
                s, rows = walk(mkt, results, params, fl)
                sp = spread(mkt, results, fl)
                print(line(fname, s, f"  в кэше {s['cash_folds']:2d} | без подбора: медиана "
                                     f"{sp['median'] * 100:+.0f}%, в плюсе {sp['share_pos'] * 100:.0f}% из {len(params)}"))
                out[f"{uname}|{slots}|{fname}"] = {"wf": s, "rows": rows, "spread": sp, "n": len(params)}
    print(f"\nВсего вариантов перебрано: {out['variants']}")
    (bt.DATA / "wf.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
