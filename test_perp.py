"""Tests for the paper perpetual-futures bot.  Run: .venv/bin/python -m unittest test_perp -v"""
import sqlite3
import unittest

import perp

SLIP = 0.0


def candle(t, o, h, low, c):
    return [t * 60000, o, h, low, c, 1, 0, 1, 1, 0.5]


class PerpTest(unittest.TestCase):
    def setUp(self):
        self.con = sqlite3.connect(":memory:")
        self.con.row_factory = sqlite3.Row
        self.con.executescript("""
        CREATE TABLE bots(name TEXT, cash REAL, qty REAL, entry REAL, stop REAL, tp REAL, entry_ts INTEGER,
            symbol TEXT, entries_today INTEGER, last_tick INTEGER);
        CREATE TABLE trades(id INTEGER PRIMARY KEY, ts INTEGER, bot TEXT, side TEXT, price REAL, qty REAL, fee REAL,
            cash_after REAL, pnl REAL, reason TEXT, symbol TEXT);
        INSERT INTO bots VALUES('degen', 100, 0, 0, 0, 0, 0, 'BTCUSDT', 0, 0);
        """)

    def bot(self):
        return self.con.execute("SELECT * FROM bots").fetchone()

    def equity(self, price):
        b = self.bot()
        return b["cash"] + b["qty"] * price

    def test_long_x5_gains_five_times_the_move_minus_fees(self):
        perp.open_position(self.con, self.bot(), "SOLUSDT", "long", 5, 1.0, 100, 98, 104, SLIP, 1, "t")
        self.assertAlmostEqual(self.equity(100), 100 - 500 * perp.FEE)
        self.assertAlmostEqual(self.equity(102), 100 + 10 - 500 * perp.FEE)     # +2% x5 = +10
        perp.close_position(self.con, self.bot(), 102, SLIP, 2, "tp")
        pnl = self.con.execute("SELECT pnl FROM trades WHERE side='sell'").fetchone()[0]
        self.assertAlmostEqual(pnl, 10 - 500 * perp.FEE - 510 * perp.FEE)
        self.assertAlmostEqual(self.bot()["cash"], 100 + pnl)

    def test_short_profits_when_price_falls(self):
        perp.open_position(self.con, self.bot(), "SOLUSDT", "short", 4, 0.5, 100, 102, 95, SLIP, 1, "t")
        self.assertAlmostEqual(self.equity(95), 100 + 200 * 0.05 - 200 * perp.FEE)  # 50 margin x4 = 200 notional
        perp.close_position(self.con, self.bot(), 95, SLIP, 2, "tp")
        self.assertEqual(self.con.execute("SELECT side FROM trades ORDER BY id DESC").fetchone()[0], "cover")
        self.assertGreater(self.bot()["cash"], 109)

    def test_stop_fires_on_candle_and_beats_liquidation(self):
        perp.open_position(self.con, self.bot(), "SOLUSDT", "long", 10, 1.0, 100, 97, 110, SLIP, 1, "t")
        perp.check_exits(self.con, self.bot(), [candle(2, 100, 100, 80, 81)], SLIP, 3)   # -20% candle
        last = self.con.execute("SELECT reason, pnl FROM trades ORDER BY id DESC").fetchone()
        self.assertIn("stop-loss", last["reason"])
        self.assertAlmostEqual(self.bot()["cash"], 100 - 30 - 1000 * perp.FEE - 970 * perp.FEE)

    def test_short_stop_above(self):
        perp.open_position(self.con, self.bot(), "SOLUSDT", "short", 2, 1.0, 100, 103, 90, SLIP, 1, "t")
        perp.check_exits(self.con, self.bot(), [candle(2, 100, 104, 99, 103)], SLIP, 3)
        self.assertIsNone(perp.position(self.con, "degen"))
        self.assertLess(self.bot()["cash"], 100)


class PerpValidateTest(unittest.TestCase):
    def test_leverage_is_cut_so_stop_fires_before_liquidation(self):
        d = perp.validate({"action": "long", "leverage": 10, "size": 1.0, "stop_price": 95, "take_profit_price": 115},
                          100, 100, 99, 101, None, 1.2)
        self.assertEqual(d["action"], "long")
        self.assertLessEqual(d["leverage"], 0.8 / 0.054)                     # 5% stop -> at most 14x... capped
        self.assertLess(0.05, 0.8 * (1 / d["leverage"] - perp.MAINT) + 1e-9)

    def test_tight_short_stop_moved_above_last_hour_high(self):
        d = perp.validate({"action": "short", "leverage": 3, "stop_price": 100.2, "take_profit_price": 95},
                          100, 100, 98, 101, None, 1.2)
        self.assertAlmostEqual(d["stop"], 101 * 1.001)

    def test_bad_reward_risk_blocked(self):
        d = perp.validate({"action": "long", "stop_price": 98, "take_profit_price": 101}, 100, 100, 99, 101, None, 1.2)
        self.assertEqual(d["action"], "hold")

    def test_cannot_open_twice(self):
        d = perp.validate({"action": "short", "stop_price": 102, "take_profit_price": 90}, 100, 100, 98, 101, "long", 1.2)
        self.assertEqual(d["action"], "hold")


if __name__ == "__main__":
    unittest.main()
