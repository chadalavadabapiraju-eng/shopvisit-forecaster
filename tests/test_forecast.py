import unittest
from datetime import date, timedelta
import numpy as np
import pandas as pd
from svf.fleet import build_fleet
from svf.forecast import Params, _egt_driver, forecast_engine, forecast_fleet, spare_coverage, shortfall_windows

TODAY = date(2026, 11, 15)

class ForecastTests(unittest.TestCase):
    def setUp(self):
        self.engine = build_fleet(TODAY)[0]
        self.params = Params()

    def history(self, values):
        self.engine.cslsv = 1100
        self.engine.egt_history = pd.DataFrame({"cslsv": np.arange(len(values)) * 100, "egt_margin_c": values})

    def test_below_floor_rising_and_flat_force_removal(self):
        for values in (np.linspace(1, 2, 12), np.ones(12)):
            with self.subTest(values=values):
                self.history(values)
                row = forecast_engine(self.engine, 125, TODAY, self.params)
                self.assertEqual(row["driver"], "EGT margin")
                self.assertEqual(row["cycles_to_sv"], 0)
                self.assertEqual(row["sv_date_late"], TODAY)

    def test_latest_breached_reading_cannot_be_hidden_by_fit(self):
        self.history([30.] * 11 + [1.])
        self.assertEqual(_egt_driver(self.engine, self.params)["cycles_to_egt"], 0)

    def test_healthy_rising_margin_has_no_signal(self):
        self.history(np.linspace(50, 60, 12))
        self.assertTrue(np.isinf(_egt_driver(self.engine, self.params)["cycles_to_egt"]))

    def test_invalid_history(self):
        for values in ([10, 9], [10, float("nan"), 8]):
            self.history(values)
            with self.assertRaises(ValueError):
                _egt_driver(self.engine, self.params)
        self.history([10, 9, 8])
        self.engine.egt_history["cslsv"] = 0
        with self.assertRaises(ValueError):
            _egt_driver(self.engine, self.params)

    def test_llp_buffer_respected_at_each_scenario_utilisation(self):
        self.history(np.linspace(100, 99, 12))
        self.engine.llps["remaining"] = 10000
        row = forecast_engine(self.engine, 125, TODAY, self.params)
        self.assertEqual(row["driver"], "LLP limit")
        self.assertEqual(row["cycles_to_sv"], 9500)
        for key, factor in (("sv_date_early", 1.1), ("sv_date", 1), ("sv_date_late", .9)):
            consumed = (row[key] - TODAY).days / 30.4 * self.engine.cycles_per_month * factor
            self.assertLessEqual(consumed, 9500 + 1e-6)
        self.assertLessEqual(row["sv_date_early"], row["sv_date"])
        self.assertLessEqual(row["sv_date"], row["sv_date_late"])

    def test_invalid_inputs(self):
        for kwargs in ({"utilisation_factor": 0}, {"spare_engines": -1}, {"shop_tat_days": 1.5},
                       {"health_scale": float("inf")}, {"rul_rmse": float("nan")}, {"spare_engines": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Params(**kwargs)
        for rul in (-1, float("nan"), float("inf")):
            with self.subTest(rul=rul), self.assertRaises(ValueError):
                forecast_engine(self.engine, rul, TODAY, self.params)
        self.engine.cycles_per_month = 0
        with self.assertRaises(ValueError):
            forecast_engine(self.engine, 10, TODAY, self.params)

    def test_prediction_validation(self):
        for predictions in (pd.DataFrame({"unit": [1, 1], "pred_rul": [10, 20]}),
                            pd.DataFrame({"unit": [999], "pred_rul": [10]})):
            with self.assertRaises(ValueError):
                forecast_fleet([self.engine], predictions, TODAY, self.params)
        self.assertTrue(forecast_fleet([], pd.DataFrame(), TODAY, self.params).empty)

    def test_coverage_includes_distant_overlap_and_full_tat(self):
        far = TODAY + timedelta(days=1300)
        fc = pd.DataFrame({"sv_date": [TODAY, far, far, far]})
        cov = spare_coverage(fc, self.params)
        gaps = shortfall_windows(cov)
        self.assertEqual(len(gaps), 1)
        self.assertEqual(gaps[0], {"start": far, "end": far + timedelta(days=74), "max_aog_risk_engines": 1})
        self.assertEqual(cov.date.max().date(), far + timedelta(days=74))
        with self.assertRaisesRegex(ValueError, "truncate"):
            spare_coverage(fc, self.params, 1100)

    def test_return_day_is_available_and_zero_tat(self):
        fc = pd.DataFrame({"sv_date": [TODAY, TODAY + timedelta(days=2)]})
        cov = spare_coverage(fc, Params(shop_tat_days=2, spare_engines=0))
        self.assertEqual(cov.engines_in_shop.tolist(), [1, 1, 1, 1])
        self.assertEqual(spare_coverage(fc, Params(shop_tat_days=0)).engines_in_shop.max(), 0)

    def test_empty_and_invalid_coverage(self):
        self.assertTrue(spare_coverage(pd.DataFrame(), self.params).empty)
        self.assertEqual(shortfall_windows(spare_coverage(pd.DataFrame(), self.params)), [])
        with self.assertRaises(ValueError):
            spare_coverage(pd.DataFrame({"sv_date": [None]}), self.params)

if __name__ == "__main__":
    unittest.main()
