import os
import unittest
import warnings
from datetime import date

os.environ.setdefault("SVF_HEALTH_SOURCE", "synthetic")

import numpy as np
import pandas as pd

from svf import stress
from svf.forecast import Params
from svf.history import BETA_TRUE, baseline_stress, build_log_cards, build_visit_history
from svf.predlog import PredictionLog
from svf.service import build_snapshot

TODAY = date(2026, 11, 15)


class StressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snap = build_snapshot(TODAY, Params())
        cls.visits = build_visit_history(cls.snap.engines, TODAY)
        cls.cards = build_log_cards(cls.visits)
        cls.base = baseline_stress(cls.visits)
        cls.model = stress.fit_interval_model(cls.visits)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # no deprecation noise from the estimator
            cls.smodel = stress.fit_structure_model(cls.cards, n_boot=15)

    def scen(self, ratings=None):
        return stress.stress_scenario(self.snap.forecast, ratings or {}, self.base, self.model, self.snap.params)

    def test_learned_sensitivity_is_near_authored_truth(self):
        self.assertLess(self.model.beta, 0)
        self.assertAlmostEqual(self.model.beta, -BETA_TRUE, delta=0.35)
        self.assertGreater(self.model.r2, 0.3)

    def test_too_little_history_is_rejected(self):
        with self.assertRaises(ValueError):
            stress.fit_interval_model(self.visits.head(10))

    def test_baseline_rating_reproduces_layer_one(self):
        sc = self.scen()
        self.assertTrue((sc.shift_days == 0).all())
        self.assertTrue((sc.layer2_date == sc.layer1_date).all())

    def test_more_stress_never_moves_dates_later_and_llp_never_moves(self):
        sc = self.scen({e: r * 1.3 for e, r in self.base.items()})
        self.assertTrue((sc.shift_days <= 0).all())
        self.assertTrue((sc.shift_days < 0).any())
        llp_only = sc[(sc.layer1_driver == "LLP limit") & (sc.layer2_driver == "LLP limit")]
        self.assertTrue((llp_only.shift_days == 0).all())
        calm = self.scen({e: r * 0.8 for e, r in self.base.items()})
        self.assertTrue((calm.shift_days >= 0).all())

    def test_windows_and_service_dates_are_ordered(self):
        sc = self.scen({e: r * 1.2 for e, r in self.base.items()})
        self.assertTrue((pd.to_datetime(sc.layer2_early) <= pd.to_datetime(sc.layer2_date)).all())
        self.assertTrue((pd.to_datetime(sc.layer2_date) <= pd.to_datetime(sc.layer2_late)).all())
        days = (pd.to_datetime(sc.back_in_service) - pd.to_datetime(sc.out_of_service)).dt.days
        self.assertTrue((days == self.snap.params.shop_tat_days).all())

    def test_extrapolation_and_bad_ratings_are_handled(self):
        esn = self.snap.forecast.esn[0]
        self.assertTrue(self.scen({esn: 5.0}).set_index("esn").loc[esn, "outside_training_range"])
        for bad in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                self.scen({esn: bad})

    def test_historical_average_table(self):
        t = stress.historical_average_table(self.snap.engines, self.visits, self.snap.forecast)
        self.assertEqual(len(t), len(self.snap.forecast))
        self.assertTrue((t.cycles_left >= 0).all())
        self.assertEqual(t.avg_interval_cycles.nunique(), 1)

    def test_structure_model_stress_raises_risk(self):
        self.assertGreater(self.smodel.stress_coef, 0)
        lo, _, _ = self.smodel.predict(["CRF-STRUT-7"], [0.8], [20000])
        hi, _, _ = self.smodel.predict(["CRF-STRUT-7"], [1.3], [20000])
        self.assertGreater(hi[0], lo[0])

    def test_priorities_are_ranked_and_respect_today(self):
        sc = self.scen({e: r * 1.3 for e, r in self.base.items()})
        pr = stress.prioritise_positions(self.cards, self.smodel, self.snap.engines, sc, TODAY, {"HPT": 1.3})
        self.assertEqual(len(pr), len(sc) * 10)
        self.assertTrue(pr.p_scenario.between(0, 1).all())
        self.assertTrue((pr.p_lo80 <= pr.p_hi80).all())
        flagged = pr[pr.inspect_early]
        self.assertFalse(flagged.empty)
        self.assertTrue((pd.to_datetime(flagged.inspect_by) >= pd.Timestamp(TODAY)).all())
        self.assertTrue((pd.to_datetime(flagged.inspect_by) <= pd.to_datetime(flagged.induction_date)).all())
        self.assertTrue(pr.inspect_by[~pr.inspect_early].isna().all())
        one = pr[pr.esn == sc.esn[0]]
        self.assertEqual(sorted(one.priority_rank), list(range(1, 11)))
        # the module multiplier raises HPT positions only
        plain = stress.prioritise_positions(self.cards, self.smodel, self.snap.engines, sc, TODAY)
        m = pr.merge(plain, on=["esn", "position_id"], suffixes=("_m", "_p"))
        self.assertTrue((m[m.module_m == "HPT"].p_scenario_m > m[m.module_m == "HPT"].p_scenario_p).all())
        self.assertTrue((m[m.module_m == "Fan"].p_scenario_m == m[m.module_m == "Fan"].p_scenario_p).all())

    def test_layer_two_beats_layer_one_against_the_authored_truth(self):
        ratings = {e: r * 1.35 for e, r in self.base.items()}
        sc = self.scen(ratings)
        truth = stress.simulate_true_dates(self.snap.forecast, ratings, seed=1)
        log = PredictionLog(":memory:")
        try:
            log.log_plan(self.snap.forecast, TODAY, "layer1", "s")
            log.log_plan(stress.as_forecast(sc), TODAY, "layer2", "s")
            log.simulate_outcomes(truth_dates=truth)
            s = log.summary().query("source == 'simulated'").set_index("model_version")
            self.assertEqual(set(s.index), {"layer1", "layer2"})
            self.assertLess(s.loc["layer2", "mae_days"], s.loc["layer1", "mae_days"])
        finally:
            log.close()


if __name__ == "__main__":
    unittest.main()
