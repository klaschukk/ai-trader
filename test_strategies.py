"""Tests for the non-LLM strategies.  Run: .venv/bin/python -m unittest test_strategies -v"""
import sqlite3
import unittest

import grid
import trader

FEE, SLIP = trader.FEE, trader.SLIP


def candle(t, o, h, low, c):
    return [t * 60000, o, h, low, c, 1, 0, 1, 1, 0.5]


class GridTest(unittest.TestCase):
    def setUp(self):
        self.con = sqlite3.connect(":memory:")
        self.con.row_factory = sqlite3.Row
        self.con.execute("CREATE TABLE bots(name TEXT, cash REAL, qty REAL, entry REAL, entry_ts INTEGER, last_tick INTEGER)")
        self.con.execute("INSERT INTO bots VALUES('grid', 20, 0, 0, 0, 0)")
        self.trades = []

    def bot(self):
        return self.con.execute("SELECT * FROM bots").fetchone()

    def tick(self, candles, now, price):
        log = lambda *a: self.trades.append(a)
        msg = grid.run(self.con, self.bot(), candles, price, now, FEE, SLIP, log)
        self.con.execute("UPDATE bots SET last_tick=?", (now,))
        return msg

    def test_buys_on_the_way_down_and_sells_one_level_up(self):
        self.tick([candle(0, 100, 100, 100, 100)], 60, 100.0)                     # anchor at 100
        self.tick([candle(1, 100, 100, 97.5, 97.6)], 120, 97.6)                   # crosses 99.0 and 98.0
        self.assertEqual([t[0] for t in self.trades], ["buy", "buy"])
        self.assertAlmostEqual(self.bot()["cash"], 10.0)   # lots held, so no extra base lot
        self.tick([candle(3, 97.6, 99.2, 97.6, 99.1)], 240, 99.1)                 # 98.03 -> sell at L-1 = 99.0
        sells = [t for t in self.trades if t[0] == "sell"]
        self.assertEqual(len(sells), 1)
        self.assertGreater(sells[0][5], 0)                                         # 1% step beats the costs
        self.assertAlmostEqual(sells[0][5] / 5, 0.01 - 2 * FEE - 2 * SLIP, delta=0.001)

    def test_never_spends_more_than_cash(self):
        self.tick([candle(0, 100, 100, 100, 100)], 60, 100.0)
        self.tick([candle(1, 100, 100, 90, 90)], 120, 90.0)                        # 10 levels in one candle
        self.assertEqual(len(self.trades), 4)                                      # 20 / 5 = 4 lots
        self.assertAlmostEqual(self.bot()["cash"], 0.0)

    def test_lot_bought_this_tick_does_not_sell_in_same_tick(self):
        self.tick([candle(0, 100, 100, 100, 100)], 60, 100.0)
        self.tick([candle(1, 100, 100, 98.9, 99.5), candle(2, 99.5, 100.5, 99.5, 100.4)], 180, 100.4)
        self.assertEqual([t[0] for t in self.trades], ["buy"])

    def test_base_lot_when_flat_sells_a_full_step_higher(self):
        self.tick([candle(0, 100, 100, 100, 100)], 60, 100.0)
        self.tick([candle(1, 100, 100.95, 100, 100.9)], 120, 100.9)               # no level crossed downwards
        self.assertEqual(len(self.trades), 1)
        level = self.con.execute("SELECT level FROM grid_lots").fetchone()[0]
        self.assertGreaterEqual(grid.level_price(100, level + 1), 100.9 * 1.0075)


class RangeTest(unittest.TestCase):
    base = {"price_vs_vwap_4h_pct": -1.0, "taker_buy_ratio_15m": 0.55, "ret_15m_pct": 0.1, "ret_4h_pct": -1.0}

    def test_buys_stretched_dip_and_targets_vwap(self):
        d = trader.range_decision(self.base, False)
        self.assertEqual(d["action"], "buy")
        self.assertAlmostEqual(d["take_profit_pct"], 1.0)

    def test_no_buy_while_still_dumping_or_not_stretched(self):
        self.assertEqual(trader.range_decision(dict(self.base, ret_15m_pct=-0.6), False)["action"], "hold")
        self.assertEqual(trader.range_decision(dict(self.base, price_vs_vwap_4h_pct=-0.3), False)["action"], "hold")
        self.assertEqual(trader.range_decision(dict(self.base, ret_4h_pct=-4), False)["action"], "hold")


class BasketTest(unittest.TestCase):
    coins = ["BTCUSDT", "SOLUSDT"]

    def test_buy_needs_a_known_symbol(self):
        import brain
        self.assertEqual(brain.pick_symbol({"action": "buy", "symbol": "sol"}, False, "BTCUSDT", self.coins)["symbol"], "SOLUSDT")
        self.assertEqual(brain.pick_symbol({"action": "buy", "symbol": "PEPE"}, False, "BTCUSDT", self.coins)["action"], "hold")
        self.assertEqual(brain.pick_symbol({"action": "buy"}, False, "BTCUSDT", self.coins)["action"], "hold")

    def test_sell_always_refers_to_held_coin(self):
        import brain
        d = brain.pick_symbol({"action": "sell", "symbol": "BTCUSDT"}, True, "SOLUSDT", self.coins)
        self.assertEqual(d["symbol"], "SOLUSDT")

    def test_rotate_picks_strongest_coin_with_volume(self):
        def snap(sym, ret1h, vol):
            return {"features": {"symbol": sym, "price_vs_vwap_4h_pct": 0.5, "taker_buy_ratio_15m": 0.6,
                                 "volume_15m_vs_4h_avg": vol, "ret_15m_pct": 0.2, "ret_1h_pct": ret1h}}
        snaps = {"A": snap("AUSDT", 1.0, 2.0), "B": snap("BUSDT", 2.0, 2.0), "C": snap("CUSDT", 5.0, 1.0)}
        d = trader.rotate_decision(snaps, {"qty": 0, "symbol": "BTCUSDT"})
        self.assertEqual(d["symbol"], "BUSDT")    # C is stronger but has no volume behind it


class TrendTest(unittest.TestCase):
    """unproven: BTC daily trend filter, no LLM."""

    def closes(self, last, base=100.0):
        return [base] * (trader.TREND_DAYS - 1) + [last]

    def test_buys_above_the_average_without_stop_or_target(self):
        d = trader.trend_decision(self.closes(110), False)
        self.assertEqual((d["action"], d["size"], d["stop_pct"], d["take_profit_pct"]), ("buy", 1.0, 0, 0))

    def test_stays_in_cash_below_the_average(self):
        self.assertEqual(trader.trend_decision(self.closes(90), False)["action"], "hold")

    def test_sells_only_when_the_close_is_under_the_average(self):
        self.assertEqual(trader.trend_decision(self.closes(90), True)["action"], "sell")
        self.assertEqual(trader.trend_decision(self.closes(110), True)["action"], "hold")
        self.assertEqual(trader.trend_decision([100.0] * trader.TREND_DAYS, True)["action"], "hold")   # equal: no trade

    def test_only_the_last_trend_days_closes_count(self):
        old_spike = [10_000.0] * 50 + self.closes(110)
        self.assertEqual(trader.trend_decision(old_spike, False)["action"], "buy")

    def test_no_data_means_no_trade(self):
        for closes in (None, [], [100.0] * (trader.TREND_DAYS - 1)):
            self.assertEqual(trader.trend_decision(closes, True)["action"], "hold")

    def test_daily_closes_drop_the_forming_candle(self):
        rows = [[i, "0", "0", "0", str(100 + i)] for i in range(trader.TREND_DAYS + 1)]
        real, trader.get = trader.get, lambda path, **kw: rows
        try:
            c = trader.daily_closes()
        finally:
            trader.get = real
        self.assertEqual((len(c), c[-1]), (trader.TREND_DAYS, 100.0 + trader.TREND_DAYS - 1))

    def test_registered_as_unproven_and_never_a_real_money_candidate(self):
        self.assertIn("unproven", trader.BOTS)
        self.assertIn("unproven", trader.UNPROVEN_BOTS)
        self.assertNotIn("unproven", trader.GATED_BOTS)
        self.assertNotIn("unproven", trader.LLM_BOTS)          # must never spend the subscription limit
        self.assertEqual(trader.START_OVERRIDE["unproven"], 100.0)


if __name__ == "__main__":
    unittest.main()
