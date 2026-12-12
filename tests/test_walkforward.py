import os
import shutil
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("SVF_HEALTH_SOURCE", "synthetic")

import openpyxl
import pandas as pd

from svf import fiveyear as F
from svf import walkforward as W
from svf.predlog import PredictionLog


def copy_data(data):
    return {k: v.copy() for k, v in data.items()}


class FrozenDataTests(unittest.TestCase):
    def test_committed_workbook_matches_its_checksum_and_the_seed(self):
        data = F.load_frozen()
        self.assertEqual(F.data_hash(data), F.DATA_PATH.with_suffix(".sha256").read_text().strip())
        self.assertEqual(F.data_hash(F.build_five_year_data()), F.data_hash(data))  # generator is reproducible
        self.assertEqual(sorted(data["Visits"]["year"].unique()), [1, 2, 3, 4, 5])

    def test_sheets_are_protected_and_marked_frozen(self):
        wb = openpyxl.load_workbook(F.DATA_PATH)
        self.assertTrue(all(ws.protection.sheet for ws in wb.worksheets))
        self.assertIn("FROZEN", str(wb["README"]["B2"].value))

    def test_edited_copy_is_rejected_and_overwrite_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "h.xlsx"
            shutil.copy(F.DATA_PATH, p)
            shutil.copy(F.DATA_PATH.with_suffix(".sha256"), p.with_suffix(".sha256"))
            F.load_frozen(p)  # untouched copy is fine
            wb = openpyxl.load_workbook(p)
            ws = wb["Visits"]
            ws["B2"] = pd.Timestamp("2022-01-01")  # alter one recorded visit date
            wb.save(p)
            with self.assertRaises(ValueError):
                F.load_frozen(p)
            with self.assertRaises(FileExistsError):
                F.write_frozen(p)


class WalkForwardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = F.load_frozen()
        cls.res = W.run(cls.data)

    def test_run_is_deterministic(self):
        again = W.run(F.load_frozen())
        pd.testing.assert_frame_equal(self.res["predictions"], again["predictions"])
        pd.testing.assert_frame_equal(self.res["summary"], again["summary"])

    def test_checkpoints_are_years_3_to_5_and_all_versions_present(self):
        p = self.res["predictions"]
        self.assertEqual(sorted(p.plan_date.dt.year.unique()), [2023, 2024, 2025])
        self.assertEqual(set(p.version), set(W.VERSIONS))
        self.assertEqual(len(p), 3 * len(W.VERSIONS) * len(self.data["Engines"]))
        self.assertEqual(len(self.res["summary"]), 3 * len(W.VERSIONS))

    def test_no_peeking_at_data_from_the_checkpoint_onward(self):
        for year in (3, 4, 5):
            t = F.year_start(year)
            clean, _ = W.predict_checkpoint(self.data, year)
            d = copy_data(self.data)
            future = d["Visits"]["visit_date"] >= t
            d["Visits"].loc[future, "visit_date"] += pd.Timedelta(days=200)       # move future visits
            d["Visits"].loc[future, ["interval_cycles", "avg_stress"]] = [1000, 3.0]  # and garble them
            d["EngineYears"].loc[d["EngineYears"]["year"] >= year, ["avg_stress", "cycles_flown"]] = [0.1, 1]
            # Year (year-1) stress is legitimately known; only years >= `year` must be ignored
            dirty, _ = W.predict_checkpoint(d, year)
            pd.testing.assert_frame_equal(clean, dirty, obj=f"year {year}")

    def test_training_size_matches_visits_recorded_before_each_checkpoint(self):
        m = self.res["models"].set_index("year")
        for y in (3, 4, 5):
            self.assertEqual(m.loc[y, "n_visits"], int((self.data["Visits"]["visit_date"] < F.year_start(y)).sum()))
        self.assertLess(m.loc[3, "n_visits"], m.loc[5, "n_visits"])

    def test_static_model_never_learns_after_year_3(self):
        p = self.res["predictions"]
        y3 = p[p.plan_date.dt.year == 2023].set_index(["esn", "version"])
        self.assertTrue((y3.xs("layer2", level="version").predicted == y3.xs("layer2_static", level="version").predicted).all())
        m = self.res["models"].set_index("year")
        self.assertNotEqual(m.loc[3, "b"], m.loc[5, "b"])  # layer2 parameters move; static ones are the year-3 row

    def test_scoring_uses_the_first_real_removal_inside_the_year(self):
        s = self.res["scored"]
        v = self.data["Visits"]
        for r in s[(s.in_year) & (s.version == "layer2")].head(15).itertuples():
            first = v[(v.esn == r.esn) & (v.visit_date >= r.plan_date)].visit_date.min()
            self.assertEqual(r.actual, first)
            self.assertLess(r.actual, r.plan_date + pd.DateOffset(years=1))
        counts = s[s.in_year].groupby(["plan_date", "version"]).size().unstack()
        self.assertTrue((counts.nunique(axis=1) == 1).all())  # every version is scored on the same removals

    def test_windows_are_ordered_and_overdue_engines_are_predicted_soon(self):
        p = self.res["predictions"]
        self.assertTrue(((p.window_early <= p.predicted) & (p.predicted <= p.window_late)).all())
        self.assertTrue((p.window_early <= p.window_late).all())
        over = p[p.overdue & (p.version != "layer1")]
        self.assertTrue(((over.predicted - over.plan_date).dt.days <= W.OVERDUE_DAYS + 1).all())

    def test_learned_layer_beats_the_historical_average_on_error(self):
        s = self.res["summary"].groupby("version")["mae_days"].mean()
        self.assertLess(s["layer2"], s["layer1"])

    def test_predictions_are_frozen_in_the_log(self):
        log = PredictionLog(":memory:")
        try:
            first = W.to_prediction_log(self.res, log)["new_predictions"]
            self.assertEqual(first, len(self.res["predictions"]))
            self.assertEqual(W.to_prediction_log(self.res, log)["new_predictions"], 0)
            n_out = log.db.execute("SELECT COUNT(*) FROM outcomes").fetchone()[0]
            self.assertEqual(n_out, int(self.res["scored"]["in_year"].sum()))
            # changing an input under a frozen prediction must raise, not overwrite
            d = copy_data(self.data)
            d["Engines"].loc[0, "cycles_per_month"] *= 1.5
            with self.assertRaises(RuntimeError):
                W.to_prediction_log(W.run(d), log)
            with self.assertRaises(Exception):
                log.db.execute("UPDATE predictions SET predicted_date='2000-01-01'")
        finally:
            log.close()

    def test_results_workbook_has_expected_sheets(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "r.xlsx"
            W.write_results(self.res, p, F.data_hash(self.data))
            self.assertEqual(openpyxl.load_workbook(p).sheetnames, ["README", "Summary", "Models", "PredictionsScored"])


if __name__ == "__main__":
    unittest.main()
