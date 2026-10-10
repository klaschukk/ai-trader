"""Tests for the code-side trading discipline and indicators.  Run: .venv/bin/python -m unittest test_brain -v"""
import unittest

import brain

FEE, SLIP, MAX_STOP = 0.0025, 0.0002, 3.0
FLAT = {"qty": 0, "stop": 0}
LONG = {"qty": 0.0002, "stop": 85000}


def validate(d, bot=FLAT, bid=86000, ask=86001):
    return brain.validate(d, bid, ask, bot, FEE, SLIP, MAX_STOP)


class ValidateTest(unittest.TestCase):
    def test_good_trade_passes_with_pct_fields(self):
        d = validate({"action": "buy", "size": 0.5, "stop_price": 85000, "take_profit_price": 89000})
        self.assertEqual(d["action"], "buy")
        self.assertAlmostEqual(d["stop_pct"], (1 - 85000 / (86001 * 1.0002)) * 100, places=3)
        self.assertGreaterEqual(d["rr_after_costs"], brain.MIN_RR)

    def test_poor_reward_risk_is_blocked(self):
        d = validate({"action": "buy", "size": 1.0, "stop_price": 85000, "take_profit_price": 87000})
        self.assertEqual(d["action"], "hold")
        self.assertIn("reward:risk", d["blocked"])

    def test_fees_count_against_tiny_targets(self):
        # 0.3% stop, 0.6% target: 2R on paper, under 1.5R once ~0.54% round-trip cost is included
        d = validate({"action": "buy", "stop_price": 86001 * 0.997, "take_profit_price": 86001 * 1.006})
        self.assertEqual(d["action"], "hold")

    def test_stop_further_than_max_is_clamped(self):
        d = validate({"action": "buy", "stop_price": 70000, "take_profit_price": 95000})
        self.assertAlmostEqual(d["stop_pct"], MAX_STOP, places=3)

    def test_missing_take_profit_blocks(self):
        d = validate({"action": "buy", "stop_price": 85000})
        self.assertEqual(d["action"], "hold")

    def test_garbage_output(self):
        self.assertEqual(validate({"foo": 1})["action"], "hold")
        self.assertEqual(validate({"action": "short"})["action"], "hold")

    def test_trailing_stop_only_moves_up_and_below_price(self):
        self.assertEqual(validate({"action": "hold", "new_stop_price": 85500}, LONG)["trail_to"], 85500)
        self.assertNotIn("trail_to", validate({"action": "hold", "new_stop_price": 84000}, LONG))
        self.assertNotIn("trail_to", validate({"action": "hold", "new_stop_price": 86000}, LONG))
        self.assertNotIn("trail_to", validate({"action": "hold", "new_stop_price": 85500}, FLAT))


class StructureStopTest(unittest.TestCase):
    def test_tight_stop_is_moved_under_last_hour_low(self):
        d = brain.validate({"action": "buy", "stop_price": 85900, "take_profit_price": 88000},
                           86000, 86001, FLAT, FEE, SLIP, MAX_STOP, 0.25, structure_low=85500)
        self.assertEqual(d["action"], "buy")
        self.assertAlmostEqual(d["stop_pct"], (1 - 85500 * 0.999 / (86001 * 1.0002)) * 100, places=3)

    def test_wider_stop_is_kept(self):
        d = brain.validate({"action": "buy", "stop_price": 85000, "take_profit_price": 89000},
                           86000, 86001, FLAT, FEE, SLIP, MAX_STOP, 0.25, structure_low=85500)
        self.assertAlmostEqual(d["stop_pct"], (1 - 85000 / (86001 * 1.0002)) * 100, places=3)


class PatientTest(unittest.TestCase):
    def test_exits_get_room(self):
        d = brain.patient_exits({"action": "buy", "stop_pct": 0.6, "take_profit_pct": 1.2})
        self.assertEqual((d["stop_pct"], d["take_profit_pct"]), (2.0, 3.0))
        d = brain.patient_exits({"action": "buy", "stop_pct": 2.8, "take_profit_pct": 6.0})
        self.assertEqual((d["stop_pct"], d["take_profit_pct"]), (2.8, 6.0))
        self.assertEqual(brain.patient_exits({"action": "hold"}), {"action": "hold"})


class IndicatorTest(unittest.TestCase):
    def kl(self, closes):
        return [[i * 60000, c, c + 10, c - 10, c, 1, 0, c, 1, 0.5] for i, c in enumerate(closes)]

    def test_efficiency(self):
        self.assertAlmostEqual(brain.efficiency([1, 2, 3, 4]), 1)
        self.assertAlmostEqual(brain.efficiency([1, 2, 1, 2, 1]), 0)

    def test_swing_levels(self):
        closes = [100, 105, 110, 105, 100, 95, 90, 95, 100, 102, 101]
        res, sup = brain.swing_levels(self.kl(closes), 101)
        self.assertEqual(res, [120])
        self.assertEqual(sup, [80])

    def test_candles_15m_aggregation(self):
        k1 = self.kl([100 + i for i in range(45)])
        rows = brain.candles_15m(k1)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0][1], 100)      # open of the first minute
        self.assertEqual(rows[0][4], 114)      # close of the 15th minute


if __name__ == "__main__":
    unittest.main()
