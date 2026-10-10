"""Phase 2: slow daily rules on the full Binance history, walk-forward against holding BTC.

  .venv/bin/python -m research.daily        # prints the tables, writes data/research/daily_wf.json

Protocol (written to research/LOG.md before the first run): daily candles since 2018 of every USDT pair
incl. delisted ones; universe = top 20 by 30-day volume at each day; fit 365 days -> judge the next 90,
shifted by 90, 29 folds; a fold takes the variant with the best fit-window return if that return is > 0,
else cash; 0.54% a round trip; execution at the next daily open.
"""
import json
import time

import numpy as np

from research import backtest as bt
from research import strategies as st
from research import walkforward as wf

N_FOLDS, FIT_DAYS, TEST_DAYS = 29, 365, 90
DATA = bt.DATA / "daily"


def families():
    g = wf.grid
    return {
        "D1 тренд BTC": (st.d_trend_btc, g(n=[50, 100, 150, 200])),
        "D2 тренд по корзине": (st.d_trend_basket, g(k=[3, 5], n=[50, 100, 200])),
        "D3 ротация по моментуму": (st.d_rotation, g(look=[14, 28, 56], every=[7, 14], k=[1, 3], m=[0, 100, 200])),
        "D4 пробой Дончиана": (st.d_donchian, g(n=[20, 55, 100], exit_kind=["mid", "half"], k=[1, 3], m=[0, 200])),
    }


def load():
    meta = json.loads((DATA / "universe.json").read_text())
    return bt.load(sorted(s for s, n in meta["rows"].items() if n > 0), "1d", DATA), meta


def years(eq, t0):
    """Calendar-year returns of a daily equity curve whose first point is the close before day t0."""
    out, day = {}, np.arange(len(eq) - 1) * wf.DAY + t0
    yr = np.array([time.gmtime(d / 1000).tm_year for d in day])
    for y in sorted(set(yr.tolist())):
        idx = np.where(yr == y)[0]
        out[y] = eq[idx[-1] + 1] / eq[idx[0]] - 1
    return out


def main():
    mkt, meta = load()
    fl = wf.folds(int(mkt.t[-1]) + wf.DAY, N_FOLDS, FIT_DAYS, TEST_DAYS)
    t0 = fl[0][1]
    span = f"{time.strftime('%Y-%m-%d', time.gmtime(t0 / 1000))} … {time.strftime('%Y-%m-%d', time.gmtime(mkt.t[-1] / 1000))}"
    print(f"{len(mkt.symbols)} пар, из них снятых с торгов {sum(1 for s in mkt.symbols if meta['status'][s] != 'TRADING')}; "
          f"проверочный период {span}, {N_FOLDS} отрезков по {TEST_DAYS} дней\n")
    out = {"folds": [[int(x) for x in f] for f in fl], "variants": 0, "bench": {}, "fam": {}}

    def show(name, s, extra=""):
        s["n_folds"] = N_FOLDS
        ratio = s["ret"] / s["maxdd"] if s["maxdd"] else 0.0
        print(wf.line(name, s, f"  доход/просадка {ratio:5.1f}{extra}"))

    btc = bt.hold(mkt, "BTCUSDT")
    eth = bt.hold(mkt, "ETHUSDT")
    both = {"eq": (btc["eq"] + eth["eq"]) / 2, "trades": [], "held": np.ones(mkt.n)}
    for name, res in (("держать BTC", btc), ("держать BTC+ETH поровну", both)):
        b = wf.benchmark(res, mkt, fl)
        out["bench"][name] = b
        show(name, b)
    print()
    for fname, (builder, params) in families().items():
        results = [bt.run(mkt, **builder(mkt, **p)) for p in params]
        out["variants"] += len(params)
        s, rows = wf.walk(mkt, results, params, fl, min_fit_trades=0)
        sp = wf.spread(mkt, results, fl)
        show(fname, s, f"  в кэше {s['cash_folds']:2d} | без подбора: медиана {sp['median'] * 100:+.0f}%, "
                       f"худший {sp['worst'] * 100:+.0f}%, в плюсе {sp['share_pos'] * 100:.0f}% из {len(params)}")
        fixed = [{"p": p, **{k: v for k, v in wf.window(r, mkt, t0, fl[-1][2]).items()}} for p, r in zip(params, results)]
        out["fam"][fname] = {"wf": s, "rows": rows, "spread": sp, "fixed": fixed}

    print("\nПо годам (сшитая проверка):")
    cols = {"BTC": out["bench"]["держать BTC"]["eq"], **{k.split()[0]: v["wf"]["eq"] for k, v in out["fam"].items()}}
    ys = {k: years(np.array(v), t0) for k, v in cols.items()}
    print("год   " + "".join(f"{k:>9s}" for k in cols))
    for y in sorted(ys["BTC"]):
        print(f"{y}  " + "".join(f"{ys[k].get(y, 0) * 100:+8.0f}%" for k in cols))
    out["years"] = {k: {str(y): float(v) for y, v in d.items()} for k, d in ys.items()}
    print(f"\nВариантов перебрано в фазе 2: {out['variants']}")
    (bt.DATA / "daily_wf.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
