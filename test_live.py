"""Scenario tests for live.py against a fake exchange.  Run: .venv/bin/python -m unittest test_live -v"""
import math
import sqlite3
import unittest
from unittest import mock

import live

FEE = 0.0025


class FakeExchange:
    """Spot exchange with market orders, stop-loss trigger orders, fees and locked balances."""

    def __init__(self, eur=50.0, price=74000.0, fail_stop=False):
        self.eur, self.btc, self.price, self.fail_stop = eur, 0.0, price, fail_stop
        self.orders, self.n = {}, 0
        self.has = {"createMarketBuyOrderWithCost": True}
        self.markets = {"BTC/EUR": {"limits": {"cost": {"min": 1.0}, "amount": {"min": 1e-5}}}}

    def load_markets(self):
        return self.markets

    def market(self, s):
        return self.markets[s]

    def fetch_ticker(self, s):
        return {"bid": self.price * 0.9999, "ask": self.price * 1.0001, "last": self.price}

    def locked(self):
        return sum(o["amount"] for o in self.orders.values() if o["status"] == "open")

    def fetch_balance(self):
        return {"total": {"BTC": self.btc, "EUR": self.eur},
                "free": {"BTC": self.btc - self.locked(), "EUR": self.eur}}

    def amount_to_precision(self, s, a):
        return f"{math.floor(a * 1e6) / 1e6:.6f}"

    def price_to_precision(self, s, p):
        return f"{p:.1f}"

    def _id(self):
        self.n += 1
        return str(self.n)

    def create_market_buy_order_with_cost(self, s, cost):
        assert cost <= self.eur + 1e-9, "spent more than the account has"
        px = self.price * 1.0001
        qty = cost / px
        self.eur -= cost
        self.btc += qty * (1 - FEE)
        return {"id": self._id(), "status": "closed", "filled": qty, "average": px, "cost": cost,
                "fee": {"cost": qty * FEE, "currency": "BTC"}}

    def create_order(self, s, type, side, amount, price=None, params=None):
        if params and "stopLossPrice" in params:
            if self.fail_stop:
                raise RuntimeError("stop orders not allowed")
            oid = self._id()
            self.orders[oid] = {"id": oid, "type": "stop", "side": "sell", "amount": amount,
                                "triggerPrice": params["stopLossPrice"], "status": "open"}
            return dict(self.orders[oid])
        assert side == "sell" and amount <= self.btc - self.locked() + 1e-12, "sold locked or missing BTC"
        px = self.price * 0.9999
        self.btc -= amount
        self.eur += amount * px * (1 - FEE)
        return {"id": self._id(), "status": "closed", "filled": amount, "average": px,
                "cost": amount * px, "fee": {"cost": amount * px * FEE, "currency": "EUR"}}

    def fetch_order(self, oid, s, params=None):
        raise AssertionError("market orders here are always reported filled")

    def fetch_open_orders(self, s, since=None, limit=None, params=None):
        if not (params or {}).get("trigger"):
            return []
        return [dict(o) for o in self.orders.values() if o["status"] == "open"]

    def cancel_order(self, oid, s, params=None):
        self.orders[oid]["status"] = "canceled"

    def crash_to(self, price):
        """Price falls; open stops fill at their trigger."""
        self.price = price
        for o in self.orders.values():
            if o["status"] == "open" and price <= o["triggerPrice"]:
                o["status"] = "closed"
                self.btc -= o["amount"]
                self.eur += o["amount"] * o["triggerPrice"] * (1 - FEE)


CFG = dict(live.DEFAULTS, LIVE_ENABLED="1", LIVE_API_KEY="k", LIVE_API_SECRET="s")
NOW = 1_800_000_000
BUY = {"action": "buy", "size": 1.0, "stop_pct": 2.0, "reason": "test"}


def paper(qty=0.0, entry_ts=0):
    return {"qty": qty, "entry_ts": entry_ts}


class LiveTest(unittest.TestCase):
    def setUp(self):
        self.con = sqlite3.connect(":memory:")
        self.con.row_factory = sqlite3.Row
        self.ex = FakeExchange()
        self.lv = live.Live(self.con, dict(CFG), self.ex)
        stop_file = mock.patch.object(live, "STOP_FILE", mock.Mock(exists=lambda: False))
        stop_file.start()
        self.addCleanup(stop_file.stop)

    def kinds(self):
        return [r["kind"] for r in self.con.execute("SELECT kind FROM live_events ORDER BY id")]

    def test_off_by_default(self):
        lv = live.Live(self.con, dict(live.DEFAULTS), self.ex)
        self.assertEqual(lv.sync(paper(1, NOW), BUY, 1, NOW), "off")
        self.assertEqual(self.ex.btc, 0)

    def test_buy_is_capped_and_protected_by_exchange_stop(self):
        msg = self.lv.sync(paper(0.001, NOW), BUY, 86000, NOW)
        self.assertIn("BUY 20.00", msg)                       # 50 EUR in account, cap 20
        self.assertAlmostEqual(self.ex.eur, 30.0)
        stops = [o for o in self.ex.orders.values() if o["status"] == "open"]
        self.assertEqual(len(stops), 1)
        self.assertAlmostEqual(stops[0]["triggerPrice"], self.ex.price * 1.0001 * 0.98, delta=1)
        self.assertAlmostEqual(stops[0]["amount"], self.ex.btc, delta=2e-6)

    def test_half_size(self):
        self.lv.sync(paper(0.001, NOW), dict(BUY, size=0.5), 86000, NOW)
        self.assertAlmostEqual(self.ex.eur, 40.0)

    def test_no_stop_means_no_position(self):
        self.ex.fail_stop = True
        self.lv.sync(paper(0.001, NOW), BUY, 86000, NOW)
        self.assertLess(self.ex.btc, 1e-6)
        self.assertIn("error", self.kinds())
        self.assertEqual(self.kinds()[-1], "sell")

    def test_paper_exit_cancels_stop_and_sells(self):
        self.lv.sync(paper(0.001, NOW), BUY, 86000, NOW)
        msg = self.lv.sync(paper(0), {"action": "sell"}, 86500, NOW + 900)
        self.assertIn("SELL all", msg)
        self.assertLess(self.ex.btc, 1e-6)
        self.assertFalse([o for o in self.ex.orders.values() if o["status"] == "open"])

    def test_exchange_stop_fill_is_detected_and_not_rebought(self):
        self.lv.sync(paper(0.001, NOW), BUY, 86000, NOW)
        self.ex.crash_to(72000)                               # below the 2% stop
        msg = self.lv.sync(paper(0.001, NOW), {"action": "hold"}, 85000, NOW + 900)
        self.assertIn("not chasing", msg)
        self.assertIn("closed-on-exchange", self.kinds())
        self.assertLess(self.ex.btc, 1e-6)

    def test_late_entry_is_not_chased(self):
        msg = self.lv.sync(paper(0.001, NOW - 900), {"action": "hold"}, 86000, NOW)
        self.assertIn("not chasing", msg)
        self.assertEqual(self.ex.btc, 0)

    def test_stop_file_blocks_buys(self):
        with mock.patch.object(live, "STOP_FILE", mock.Mock(exists=lambda: True)):
            msg = self.lv.sync(paper(0.001, NOW), BUY, 86000, NOW)
        self.assertIn("STOP file", msg)
        self.assertEqual(self.ex.btc, 0)

    def test_kill_switch_sells_and_disables(self):
        self.lv.sync(paper(0), {"action": "hold"}, 86000, NOW)          # records start equity 50
        self.lv.sync(paper(0.001, NOW + 900), BUY, 86000, NOW + 900)
        self.ex.orders.clear()                                           # pretend the stop never filled
        self.ex.eur -= 12                                                # 18 + ~19.4 position < 40 = start - 20%
        self.ex.price *= 0.97
        msg = self.lv.sync(paper(0.001, NOW + 900), {"action": "hold"}, 86000, NOW + 1800)
        self.assertIn("KILL SWITCH", msg)
        self.assertLess(self.ex.btc, 1e-6)
        self.assertIn("disabled", self.lv.sync(paper(0.001, NOW + 2700), BUY, 86000, NOW + 2700))

    def test_too_little_cash_skips(self):
        self.ex.eur = 0.5
        msg = self.lv.sync(paper(0.001, NOW), BUY, 86000, NOW)
        self.assertIn("below exchange minimum", msg)
        self.assertEqual(self.ex.btc, 0)

    def test_tiny_size_is_bumped_to_exchange_minimum(self):
        self.ex.markets["BTC/EUR"]["limits"]["cost"]["min"] = 10
        self.lv.sync(paper(0.001, NOW), dict(BUY, size=0.25), 86000, NOW)   # 0.25 * 20 = 5 < 10.3
        self.assertAlmostEqual(50 - self.ex.eur, 10.3, delta=0.01)

    def test_panic(self):
        self.lv.sync(paper(0.001, NOW), BUY, 86000, NOW)
        self.lv.panic("manual")
        self.assertLess(self.ex.btc, 1e-6)
        self.assertTrue(self.lv.get("disabled"))


if __name__ == "__main__":
    unittest.main()
