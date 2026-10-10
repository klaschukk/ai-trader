"""Tests of the research backtest engine: .venv/bin/python -m unittest research.test_backtest"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import trader  # noqa: E402
from research import backtest as bt  # noqa: E402
from research import strategies as st  # noqa: E402

NAN = float("nan")
RT = (1 - bt.FEE) ** 2 * (1 - bt.SLIP) / (1 + bt.SLIP)      # what is left of 1.0 after a flat round trip


def market(bars, symbols=("AAAUSDT",)):
    """bars: per symbol a list of (open, high, low, close)."""
    a = np.array(bars, dtype=float)
    if a.ndim == 2:
        a = a[None]
    n = a.shape[1]
    one = np.ones((len(symbols), n))
    return bt.Market(symbols, np.arange(n) * 3_600_000, o=a[:, :, 0], h=a[:, :, 1], l=a[:, :, 2],
                     c=a[:, :, 3], v=one, qv=a[:, :, 3], tb=one * 0.5)


def flat(n, px=100.0):
    return [(px, px, px, px)] * n


def sig(n, *bars, n_sym=1, sym=0):
    s = np.full((n_sym, n), NAN)
    for b in bars:
        s[sym, b] = 1.0
    return s


def flag(n, *bars, n_sym=1, sym=0):
    s = np.zeros((n_sym, n), dtype=bool)
    for b in bars:
        s[sym, b] = True
    return s


class EngineTest(unittest.TestCase):
    def test_costs_match_the_live_bot(self):
        self.assertEqual((bt.FEE, bt.SLIP), (trader.FEE, trader.SLIP))
        self.assertAlmostEqual(1 - RT, 0.0054, places=4)

    def test_flat_round_trip_costs_054_pct(self):
        r = bt.run(market(flat(6)), sig(6, 1), flag(6, 3))
        self.assertEqual(len(r["trades"]), 1)
        self.assertAlmostEqual(r["trades"][0]["ret"], RT - 1, places=9)
        self.assertAlmostEqual(r["eq"][-1], RT, places=9)

    def test_entry_at_next_open_not_at_signal_close(self):
        bars = [(100, 100, 100, 100), (100, 100, 100, 100), (110, 110, 110, 110), (110, 110, 110, 110)]
        r = bt.run(market(bars), sig(4, 1), flag(4, 2))
        t = r["trades"][0]
        self.assertEqual((t["in"], t["out"]), (2, 3))
        self.assertAlmostEqual(t["entry"], 110 * (1 + bt.SLIP))      # paid the gap, not the signal close of 100
        self.assertAlmostEqual(t["ret"], RT - 1, places=9)

    def test_signal_on_last_bar_does_nothing(self):
        r = bt.run(market(flat(3)), sig(3, 2))
        self.assertEqual((r["trades"], r["open"]), ([], []))

    def test_stop_and_target_in_one_bar_takes_the_stop(self):
        bars = flat(2) + [(100, 104, 97, 103)] + flat(1, 103)
        r = bt.run(market(bars), sig(4, 1), stop=0.02, tp=0.03)
        t = r["trades"][0]
        self.assertEqual(t["why"], "stop")
        self.assertAlmostEqual(t["exit"], 100 * (1 + bt.SLIP) * 0.98)

    def test_target_alone(self):
        bars = flat(2) + [(100, 100.5, 99.5, 100), (100, 104, 99.5, 103)]
        t = bt.run(market(bars), sig(4, 1), stop=0.02, tp=0.03)["trades"][0]
        self.assertEqual((t["why"], t["out"]), ("target", 3))
        self.assertAlmostEqual(t["exit"], 100 * (1 + bt.SLIP) * 1.03)

    def test_gap_through_stop_fills_at_the_open(self):
        bars = flat(3) + [(90, 91, 89, 90)]
        t = bt.run(market(bars), sig(4, 1), stop=0.02)["trades"][0]
        self.assertEqual((t["why"], t["exit"]), ("stop", 90))

    def test_gap_through_target_is_not_credited(self):
        bars = flat(3) + [(110, 111, 109, 110)]
        t = bt.run(market(bars), sig(4, 1), tp=0.03)["trades"][0]
        self.assertAlmostEqual(t["exit"], 100 * (1 + bt.SLIP) * 1.03)

    def test_trailing_stop_only_moves_up_and_from_the_next_bar(self):
        bars = flat(2) + [(100, 110, 100, 110),     # entry bar: high 110 -> stop becomes 105 for the next bar
                          (110, 110, 106, 107),     # low 106 stays above 105; trail would be 105 again
                          (107, 107, 104, 104)]     # 104 <= 105 -> stopped at 105
        r = bt.run(market(bars), sig(5, 1), trail=5.0)
        t = r["trades"][0]
        self.assertEqual((t["why"], t["out"], t["exit"]), ("stop", 4, 105.0))

    def test_two_slots_split_the_capital(self):
        m = market([flat(4), [(50, 50, 50, 50)] * 3 + [(100, 100, 100, 100)]], ("AAAUSDT", "BBBUSDT"))
        score = np.full((2, 4), NAN)
        score[:, 1] = [1.0, 2.0]
        r = bt.run(m, score, slots=2)
        self.assertEqual(len(r["open"]), 2)
        half = 0.5 * (1 - bt.FEE) / (1 + bt.SLIP)
        self.assertAlmostEqual(r["eq"][-1], half * 1 + half * 2, places=9)

    def test_one_slot_takes_the_best_score_and_no_second_coin(self):
        m = market([flat(4), flat(4, 50)], ("AAAUSDT", "BBBUSDT"))
        score = np.full((2, 4), NAN)
        score[:, 1] = [1.0, 2.0]
        score[0, 2] = 5.0
        r = bt.run(m, score)
        self.assertEqual([p["symbol"] for p in r["open"]], ["BBBUSDT"])

    def test_exit_and_reentry_in_another_coin_on_the_same_open(self):
        m = market([flat(5), flat(5, 50)], ("AAAUSDT", "BBBUSDT"))
        score = np.full((2, 5), NAN)
        score[0, 0], score[1, 2] = 1.0, 1.0
        r = bt.run(m, score, flag(5, 2, n_sym=2))
        self.assertEqual((r["trades"][0]["symbol"], r["trades"][0]["out"]), ("AAAUSDT", 3))
        self.assertEqual((r["open"][0]["symbol"], r["open"][0]["in"]), ("BBBUSDT", 3))

    def test_limit_entry_needs_a_trade_strictly_below_the_limit(self):
        touch = flat(2) + [(100, 101, 100, 101)] + flat(1, 101)
        through = flat(2) + [(100, 101, 99.9, 101)] + flat(1, 101)
        self.assertEqual(bt.run(market(touch), sig(4, 1), limit_entry=True, fee_in=0.0012)["open"], [])
        r = bt.run(market(through), sig(4, 1), limit_entry=True, fee_in=0.0012)
        self.assertEqual(r["open"][0]["entry"], 100)
        self.assertAlmostEqual(r["eq"][-1], (1 - 0.0012) * 101 / 100, places=9)

    def test_no_look_ahead_future_bars_do_not_change_past_trades(self):
        rng = np.random.default_rng(7)
        n = 400
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (3, n)), axis=1))
        o = np.concatenate((c[:, :1], c[:, :-1]), axis=1)
        m = bt.Market(("AAAUSDT", "BBBUSDT", "CCCUSDT"), np.arange(n) * 900_000, o=o,
                      h=np.maximum(o, c) * 1.002, l=np.minimum(o, c) * 0.998, c=c,
                      v=rng.uniform(1, 3, (3, n)), qv=c, tb=rng.uniform(0, 3, (3, n)))
        m.tb = np.minimum(m.tb, m.v)
        m.qv = m.c * m.v
        full = bt.run(m, **st.rotate(m))
        cut = bt.run(m.cut(250), **st.rotate(m.cut(250)))
        self.assertGreater(len(cut["trades"]), 3)
        self.assertEqual(cut["trades"], [t for t in full["trades"] if t["out"] < 250][:len(cut["trades"])])
        np.testing.assert_allclose(cut["eq"], full["eq"][:250])

    def test_delisted_coin_is_sold_at_its_last_close(self):
        bars = flat(2) + [(100, 100, 100, 100), (100, 100, 80, 80), (NAN, NAN, NAN, NAN), (NAN, NAN, NAN, NAN)]
        r = bt.run(market(bars), sig(6, 1))
        t = r["trades"][0]
        self.assertEqual((t["why"], t["out"], t["exit"]), ("delisted", 4, 80.0))
        self.assertEqual(r["open"], [])
        self.assertAlmostEqual(r["eq"][-1], RT * 0.8, places=9)

    def test_stats_window(self):
        bars = flat(2) + [(100, 100, 100, 100), (100, 120, 100, 120), (120, 120, 120, 120)]
        r = bt.run(market(bars), sig(5, 1))
        s = bt.stats(r, 3, 5)
        self.assertAlmostEqual(s["ret"], 0.2, places=9)       # close of bar 2 -> close of bar 4
        self.assertEqual(s["trades"], 0)                      # the trade was opened on bar 2, before the window
        self.assertEqual(bt.stats(r)["trades"], 0)            # still open: not a closed trade


class RotateRuleTest(unittest.TestCase):
    """The 15m reproduction must pick what trader.rotate_decision picks from the same numbers."""

    def test_same_decisions_as_the_live_rule(self):
        rng = np.random.default_rng(3)
        n, syms = 300, ("AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT")
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.004, (4, n)), axis=1))
        v = rng.uniform(1, 4, (4, n))
        m = bt.Market(syms, np.arange(n) * 900_000, o=c, h=c, l=c, c=c, v=v, qv=c * v,
                      tb=v * rng.uniform(0.3, 0.8, (4, n)))
        f, sg = st.rotate_features(m), st.rotate(m)
        buys = 0
        for i in range(20, n):
            snaps = {s: {"features": {"symbol": s, "price_vs_vwap_4h_pct": f["vs_vwap"][k, i] * 100,
                                      "taker_buy_ratio_15m": f["tbr"][k, i],
                                      "volume_15m_vs_4h_avg": f["vol_ratio"][k, i],
                                      "ret_15m_pct": f["ret_15m"][k, i] * 100,
                                      "ret_1h_pct": f["ret_1h"][k, i] * 100}} for k, s in enumerate(syms)}
            d = trader.rotate_decision(snaps, {"qty": 0, "symbol": None})
            col = sg["score"][:, i]
            if d["action"] == "buy":
                buys += 1
                self.assertEqual(syms[int(np.nanargmax(col))], d["symbol"])
                self.assertEqual((d["stop_pct"], d["take_profit_pct"]), (sg["stop"] * 100, sg["tp"] * 100))
            else:
                self.assertTrue(np.isnan(col).all())
            for k, s in enumerate(syms):
                held = trader.rotate_decision(snaps, {"qty": 1, "symbol": s})
                self.assertEqual(held["action"] == "sell", bool(sg["exit_sig"][k, i]))
        self.assertGreater(buys, 10)


class TrendRuleTest(unittest.TestCase):
    """The live bot's daily rule must trade exactly where the backtested D1 rule does."""

    def test_same_decisions_as_the_backtested_rule(self):
        rng = np.random.default_rng(5)
        n = 600
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, n)))[None]
        m = bt.Market(["BTCUSDT"], np.arange(n) * 86_400_000, o=c, h=c, l=c, c=c, v=c * 0 + 1, qv=c, tb=c * 0)
        sg = st.d_trend_btc(m, trader.TREND_DAYS)
        seen = set()
        for i in range(n):
            closes = c[0, :i + 1].tolist()
            flat_d, held_d = trader.trend_decision(closes, False), trader.trend_decision(closes, True)
            self.assertEqual(flat_d["action"] == "buy", bool(np.isfinite(sg["score"][0, i])), i)
            self.assertEqual(held_d["action"] == "sell", bool(sg["exit_sig"][0, i]), i)
            seen |= {flat_d["action"], held_d["action"]}
        self.assertEqual(seen, {"buy", "sell", "hold"})


def random_market(n, n_sym, step_ms, seed=11, late=0):
    """Random walk candles; the last `late` symbols start trading 80 bars in, the very last one is delisted early."""
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (n_sym, n)), axis=1))
    o = np.concatenate((c[:, :1], c[:, :-1]), axis=1)
    v = rng.uniform(1, 5, (n_sym, n)) * np.arange(1, n_sym + 1)[:, None]
    a = {"o": o, "h": np.maximum(o, c) * 1.01, "l": np.minimum(o, c) * 0.99, "c": c, "v": v, "qv": c * v, "tb": v / 2}
    for x in a.values():
        if late:
            x[-late:, :80] = NAN
            x[-1, n - 60:] = NAN
    syms = ["BTCUSDT"] + [f"C{i:02d}USDT" for i in range(1, n_sym)]
    return bt.Market(syms, np.arange(n) * step_ms, **a)


class NoLookAheadTest(unittest.TestCase):
    """Every signal array built on the first n bars must equal the first n bars of the array built on all."""

    def check(self, m, build, n_cut):
        full, cut = build(m), build(m.cut(n_cut))
        for key in ("score", "exit_sig", "stop", "trail"):
            if isinstance(full.get(key), np.ndarray):
                np.testing.assert_array_equal(cut[key], full[key][:, :n_cut], err_msg=key)
        self.assertTrue(np.isfinite(full["score"]).any(), "the rule never fires on the test data")

    def test_hourly_families(self):
        m = random_market(1500, 6, 3_600_000)
        mask = st.liquid(m, 4, 5)
        for build in (lambda x: st.rs_rotation(x, 72, 24, mask=st.liquid(x, 4, 5), btc=200),
                      lambda x: st.tsmom(x, 72, 200, btc=200),
                      lambda x: st.donchian(x, 72, "mid", btc=200),
                      lambda x: st.donchian(x, 72, "half"),
                      lambda x: st.donchian(x, 24, "atr", k=2.0, m=3.0),
                      lambda x: st.rsi_dip(x, 30, 55, 2.0, span=200)):
            self.check(m, build, 1100)
        self.assertEqual(mask.shape, m.c.shape)

    def test_daily_families(self):
        m = random_market(700, 30, 86_400_000, late=5)
        for build in (lambda x: st.d_trend_btc(x, 100),
                      lambda x: st.d_trend_basket(x, 3, 50),
                      lambda x: st.d_rotation(x, 28, 7, 3, 100),
                      lambda x: st.d_donchian(x, 55, "mid", 3, 200),
                      lambda x: st.d_donchian(x, 20, "half", 1, 0)):
            self.check(m, build, 500)

    def test_daily_universe_is_point_in_time(self):
        m = random_market(700, 30, 86_400_000, late=5)
        mask, rank = st.liquid_daily(m)
        self.assertFalse(mask[-5:, :80 + 59].any())            # a new coin needs 60 days of candles first
        self.assertFalse(mask[-1, 700 - 60:].any())            # a delisted coin drops out
        self.assertTrue((mask.sum(0)[200:] == 20).all())
        self.assertTrue(mask[-2, 300:].all())                  # volume grows with the index: late coins are top
        flat_peg = random_market(700, 30, 86_400_000)
        for k in ("o", "h", "l", "c"):
            getattr(flat_peg, k)[29] = 1.0                     # the highest-volume coin is pegged to 1.00
        self.assertFalse(st.liquid_daily(flat_peg)[0][29].any())

    def test_trend_btc_holds_only_above_the_average(self):
        n = 300
        c = np.concatenate((np.linspace(100, 200, 150), np.linspace(200, 80, 150)))[None]
        m = bt.Market(["BTCUSDT"], np.arange(n) * 86_400_000, o=c, h=c, l=c, c=c, v=c * 0 + 1, qv=c, tb=c * 0)
        r = bt.run(m, **st.d_trend_btc(m, 50))
        self.assertEqual(len(r["trades"]), 1)
        t = r["trades"][0]
        self.assertEqual(t["in"], 50)                          # first bar after 50 closes exist
        self.assertTrue(150 < t["out"] < 185)                  # sold on the way down, long before the bottom
        self.assertEqual(r["open"], [])


if __name__ == "__main__":
    unittest.main()
