import os
import unittest
from datetime import date

os.environ.setdefault("SVF_HEALTH_SOURCE", "synthetic")

import pandas as pd

from svf import damage, savings
from svf.fleet import build_fleet
from svf.forecast import Params
from svf.history import CUSTOMERS, build_log_cards, build_visit_history, spend_by_customer
from svf.predlog import PredictionLog
from svf.service import build_snapshot

TODAY = date(2026, 11, 15)


class InsightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snap = build_snapshot(TODAY, Params())
        cls.visits = build_visit_history(cls.snap.engines, TODAY)
        cls.cards = build_log_cards(cls.visits)

    def test_history_is_deterministic_and_complete(self):
        again = build_visit_history(build_fleet(TODAY), TODAY)
        pd.testing.assert_frame_equal(self.visits, again)
        self.assertEqual(len(self.cards), len(self.visits) * 10)
        self.assertEqual(set(self.cards["disposition"]) - {"None", "Blend", "Repair", "Replace"}, set())
        self.assertTrue((self.cards.loc[self.cards.finding == 0, "disposition"] == "None").all())

    def test_spend_window_is_half_open(self):
        s = spend_by_customer(self.visits, date(2026, 1, 1), date(2027, 1, 1))
        self.assertEqual(list(s.index), CUSTOMERS)
        self.assertAlmostEqual(s.sum(), self.visits[pd.to_datetime(self.visits.visit_date).dt.year == 2026]
                               .actual_cost_usd_m.sum(), places=1)

    def test_wilson_bounds(self):
        lo, hi = damage.wilson(5, 10)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)
        self.assertEqual(damage.wilson(0, 0), (0.0, 1.0))
        self.assertLess(damage.wilson(50, 100)[1] - damage.wilson(50, 100)[0],
                        damage.wilson(5, 10)[1] - damage.wilson(5, 10)[0])

    def test_flags_recover_authored_high_risk_positions(self):
        st = damage.position_stats(self.cards).set_index("position_id")
        for pos in ("HPT-SHROUD-SUP", "CRF-STRUT-7"):
            self.assertEqual(st.loc[pos, "flag"], "High")
        for pos in ("GBX-MOUNT-LUG", "LPT-CASE-HOOK", "FAN-FRAME-STRUT"):
            self.assertEqual(st.loc[pos, "flag"], "Normal")

    def test_small_samples_are_never_high(self):
        st = damage.position_stats(self.cards.head(30), min_inductions=20)
        self.assertNotIn("High", set(st["flag"]))

    def test_predictions_are_probabilities_with_ordered_intervals(self):
        st = damage.position_stats(self.cards)
        pr = damage.predict_next_inductions(self.cards, st, self.snap.forecast, self.snap.engines)
        self.assertFalse(pr.empty)
        self.assertTrue(pr.p_finding.between(0, 1).all())
        self.assertTrue((pr.p_lo80 <= pr.p_hi80).all())
        self.assertTrue((pr.p_repair_or_replace <= pr.p_finding + 1e-9).all())

    def test_backtest_beats_baseline_and_rejects_short_history(self):
        bt = damage.backtest(self.cards)
        self.assertGreater(bt["skill_vs_fleet_average"], 0)
        with self.assertRaises(ValueError):
            damage.backtest(self.cards.head(60))

    def test_spend_comparison_levers_come_from_the_engine(self):
        cmp_ = savings.spend_comparison(self.snap.engines, self.visits, TODAY, Params())
        base = cmp_[cmp_.scenario == "Baseline"]
        self.assertEqual(set(base["customer"]), set(CUSTOMERS))
        self.assertTrue((base["effect"] == "baseline").all())
        lever = cmp_[cmp_.scenario.str.contains("build goal")]
        self.assertGreater(lever["saving_vs_baseline_36m_usd_m"].sum(), 0)
        self.assertTrue(set(lever["effect"]) <= {"saves", "none", "timing only", "costs more"})
        # customers with no history must not produce a percentage
        none = cmp_[cmp_.reference_basis == "no history"]
        self.assertTrue(none["change_vs_reference_pct"].isna().all())


class PredictionLogTests(unittest.TestCase):
    def setUp(self):
        self.snap = build_snapshot(TODAY, Params())
        v = build_visit_history(self.snap.engines, TODAY)
        cards = build_log_cards(v)
        st = damage.position_stats(cards)
        self.ops = damage.predict_next_inductions(cards, st, self.snap.forecast, self.snap.engines)
        self.log = PredictionLog(":memory:")

    def tearDown(self):
        self.log.close()

    def test_logging_is_idempotent(self):
        first = self.log.log_plan(self.snap.forecast, TODAY, "t", "sid", self.ops)
        self.assertEqual(first, len(self.snap.forecast) + len(self.ops))
        self.assertEqual(self.log.log_plan(self.snap.forecast, TODAY, "t", "sid", self.ops), 0)

    def test_predictions_cannot_be_edited_or_deleted(self):
        self.log.log_plan(self.snap.forecast, TODAY, "t", "sid")
        for sql in ("DELETE FROM predictions", "UPDATE predictions SET predicted='x'"):
            with self.assertRaises(Exception):
                self.log.db.execute(sql)

    def test_visit_outcome_scoring(self):
        self.log.log_plan(self.snap.forecast, TODAY, "t", "sid")
        row = self.log.db.execute("SELECT id, predicted_date, window_start, window_end FROM predictions "
                                  "WHERE kind='shop_visit_date' LIMIT 1").fetchone()
        pid, pred, lo, hi = row[0], *(date.fromisoformat(x) for x in row[1:])
        self.log.record_visit_outcome(pid, hi + pd.Timedelta(days=30))
        t = self.log.table().set_index("id").loc[pid]
        self.assertEqual(t["correct"], 0)
        self.assertEqual(t["error_days"], (hi - pred).days + 30)
        self.log.record_visit_outcome(pid, pred)  # a correction replaces the outcome only
        self.assertEqual(self.log.table().set_index("id").loc[pid, "correct"], 1)

    def test_finding_outcome_scoring_and_wrong_kind(self):
        self.log.log_plan(self.snap.forecast, TODAY, "t", "sid", self.ops)
        pid, prob = self.log.db.execute("SELECT id, probability FROM predictions "
                                        "WHERE kind='structure_finding' LIMIT 1").fetchone()
        self.log.record_finding_outcome(pid, True)
        t = self.log.table().set_index("id").loc[pid]
        self.assertAlmostEqual(t["brier"], (prob - 1) ** 2)
        self.assertEqual(t["correct"], int(prob >= 0.5))
        with self.assertRaises(ValueError):
            self.log.record_visit_outcome(pid, TODAY)

    def test_simulated_outcomes_are_tagged_and_summarised_separately(self):
        self.log.log_plan(self.snap.forecast, TODAY, "t", "sid", self.ops)
        n = self.log.simulate_outcomes(seed=3)
        self.assertEqual(n, len(self.snap.forecast) + len(self.ops))
        self.assertEqual(set(self.log.table()["source"]), {"simulated"})
        s = self.log.summary()
        self.assertEqual(set(s[s.source != "pending"]["source"]), {"simulated"})
        self.assertEqual(self.log.simulate_outcomes(seed=3), 0)  # nothing left to simulate


if __name__ == "__main__":
    unittest.main()
