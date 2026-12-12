import hashlib
import os
import unittest

os.environ.setdefault("SVF_HEALTH_SOURCE", "synthetic")

import pandas as pd

from svf import casefile as C
from svf import cohort
from svf import fiveyear as F
from svf import walkforward as W

# SHA-256 of every Year 3-5 prediction made by layer1, layer2_static and layer2 BEFORE the cohort
# layer existed. Adding layers must never change what was already predicted.
GOLDEN_FROZEN_PREDICTIONS = "608e40d000db37c184d11b248769104d86b27b6cfa2b278a83b0f1834faca5e6"


def planted(data, factor=0.7):
    """Copy of the data where Customer A's intervals are 30% shorter than stress explains."""
    d = {k: v.copy() for k, v in data.items()}
    cust = d["Engines"].set_index("esn")["customer"]
    m = d["Visits"]["esn"].map(cust) == "Customer A (fictional)"
    d["Visits"].loc[m, "interval_cycles"] = (d["Visits"].loc[m, "interval_cycles"] * factor).astype(int)
    return d


class GrainTests(unittest.TestCase):
    def test_check_grain(self):
        ok = pd.DataFrame({"a": [1, 2], "b": ["x", "x"]})
        C.check_grain(ok, ["a"])
        for bad, keys in ((pd.DataFrame({"a": [1, 1]}), ["a"]), (pd.DataFrame({"a": [1, None]}), ["a"]), (ok, ["z"])):
            with self.assertRaises(ValueError):
                C.check_grain(bad, keys)

    def test_safe_merge_blocks_fan_out(self):
        left = pd.DataFrame({"k": [1, 2], "v": [1, 2]})
        dup = pd.DataFrame({"k": [1, 1, 2], "w": [1, 2, 3]})
        with self.assertRaises(Exception):
            C.safe_merge(left, dup, ["k"], "many_to_one")
        self.assertEqual(len(C.safe_merge(left, dup.drop_duplicates("k"), ["k"])), 2)

    def test_visit_table_keeps_one_row_per_visit(self):
        d = F.load_frozen()
        t = cohort.interval_table(d["Visits"], d["Engines"])
        self.assertEqual(len(t), len(d["Visits"]))
        C.check_grain(t, ["esn", "visit_date"], "interval table")


class AsOfTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = F.load_frozen()

    def test_view_excludes_checkpoint_and_later(self):
        for y in (3, 4, 5):
            v = F.asof_view(self.data, y)
            C.assert_as_of(v, y)
            self.assertLess(v["Visits"]["visit_date"].max(), F.year_start(y))
        with self.assertRaises(ValueError):
            C.assert_as_of(self.data, 3)  # the full workbook is not an as-of view

    def test_case_file_ignores_everything_after_the_checkpoint(self):
        for y in (3, 4, 5):
            clean = C.build_case_files(F.asof_view(self.data, y), y)
            d = {k: v.copy() for k, v in self.data.items()}
            fut = d["Visits"]["visit_date"] >= F.year_start(y)
            d["Visits"].loc[fut, ["interval_cycles", "avg_stress"]] = [10, 3.0]
            d["Visits"].loc[fut, "visit_date"] += pd.Timedelta(days=90)
            d["EngineYears"].loc[d["EngineYears"]["year"] >= y, "avg_stress"] = 0.1
            dirty = C.build_case_files(F.asof_view(d, y), y)
            pd.testing.assert_frame_equal(clean, dirty, obj=f"case file year {y}")

    def test_case_file_shape_flags_and_no_outcome_columns(self):
        c = C.build_case_files(F.asof_view(self.data, 4), 4)
        C.check_grain(c, C.GRAIN["engine_date"])
        self.assertEqual(len(c), len(self.data["Engines"]))
        for col in ("layer1_date", "layer2_date", "cohort_date", "flag_overdue", "flag_layers_disagree_days", "sources"):
            self.assertIn(col, c.columns)
        self.assertFalse(any("actual" in col or "deviation" in col for col in c.columns))
        self.assertTrue((c.layer2_early <= c.layer2_date).all() and (c.layer2_date <= c.layer2_late).all())

    def test_manifest_changes_with_data_before_but_not_after_the_checkpoint(self):
        y = 4
        v = F.asof_view(self.data, y)
        c = C.build_case_files(v, y)
        m = C.manifest(v, c, y)
        self.assertEqual(m, C.manifest(v, c, y))
        later = {k: x.copy() for k, x in self.data.items()}
        later["Visits"].loc[later["Visits"]["visit_date"] >= F.year_start(y), "interval_cycles"] = 1
        v2 = F.asof_view(later, y)
        self.assertEqual(C.manifest(v2, C.build_case_files(v2, y), y), m)
        earlier = {k: x.copy() for k, x in self.data.items()}
        earlier["Visits"].loc[0, "interval_cycles"] += 500
        v3 = F.asof_view(earlier, y)
        m3 = C.manifest(v3, C.build_case_files(v3, y), y)
        self.assertNotEqual(m3["data_sha256"], m["data_sha256"])
        self.assertNotEqual(m3["case_file_sha256"], m["case_file_sha256"])

    def test_predicting_from_the_view_equals_predicting_from_everything(self):
        for y in (3, 5):
            a, _ = W.predict_checkpoint(self.data, y)
            b, _ = W.predict_checkpoint(F.asof_view(self.data, y), y)
            pd.testing.assert_frame_equal(a, b)

    def test_sealed_outcomes_are_the_first_removal_after_the_checkpoint(self):
        o = C.sealed_outcomes(self.data, 4)
        self.assertTrue((o.actual >= F.year_start(4)).all())
        self.assertEqual(o.esn.is_unique, True)


class CohortTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = F.load_frozen()

    def test_no_cohort_earns_a_place_when_the_data_has_none(self):
        for y in (3, 4, 5):
            ch = cohort.choose(F.asof_view(self.data, y)["Visits"], self.data["Engines"], F.year_start(y))
            self.assertIsNone(ch.name, ch.reason)

    def test_thin_history_selects_nothing(self):
        ch = cohort.choose(F.asof_view(self.data, 2)["Visits"], self.data["Engines"], F.year_start(2))
        self.assertIsNone(ch.name)
        self.assertIn("not enough", ch.reason)

    def test_cohort_layer_equals_layer2_when_nothing_is_chosen(self):
        p, _ = W.predict_checkpoint(self.data, 4)
        a = p[p.version == "layer2"].set_index("esn")
        b = p[p.version == "layer2_cohort"].set_index("esn")
        self.assertTrue((a.predicted == b.predicted).all())
        self.assertTrue((b.cohort_level == "fleet").all())

    def test_planted_customer_effect_is_found_and_moves_dates_earlier(self):
        d = planted(self.data)
        ch = cohort.choose(F.asof_view(d, 5)["Visits"], d["Engines"], F.year_start(5))
        self.assertIsNotNone(ch.name, ch.reason)
        self.assertGreaterEqual(ch.gains[ch.name], cohort.MIN_GAIN)
        p, _ = W.predict_checkpoint(d, 5)
        a, b = (p[p.version == v].set_index("esn") for v in ("layer2", "layer2_cohort"))
        cust = d["Engines"].set_index("esn")["customer"]
        affected = [e for e in a.index if cust[e] == "Customer A (fictional)" and b.loc[e, "cohort_level"] != "fleet"]
        self.assertTrue(affected)
        self.assertTrue(all(b.loc[e, "predicted"] <= a.loc[e, "predicted"] for e in affected))
        self.assertTrue(any(b.loc[e, "predicted"] < a.loc[e, "predicted"] for e in affected))
        # the other customers, now above the fleet fit that Customer A pulled down, move later or stay
        others = [e for e in a.index if cust[e] != "Customer A (fictional)" and b.loc[e, "cohort_level"] != "fleet"]
        self.assertTrue(others)
        self.assertTrue(all(b.loc[e, "predicted"] >= a.loc[e, "predicted"] for e in others))

    def test_small_cohorts_fall_back_to_the_fleet(self):
        tabs = {"customer": {("X",): (0.5, cohort.MIN_COHORT - 1)}}
        self.assertEqual(cohort.lookup(tabs, "customer", {"customer": "X"}), (0.0, "fleet", 0))
        tabs = {"customer": {("X",): (0.5, cohort.MIN_COHORT)}}
        self.assertEqual(cohort.lookup(tabs, "customer", {"customer": "X"})[1], "customer")

    def test_two_column_cohort_falls_back_to_its_first_column(self):
        tabs = {"customer_x_util": {("A", "low"): (0.9, 3)}, "customer": {("A",): (0.2, 40)}}
        adj, level, n = cohort.lookup(tabs, "customer_x_util", {"customer": "A", "util_band": "low"})
        self.assertEqual((adj, level, n), (0.2, "customer", 40))


class FrozenPredictionTests(unittest.TestCase):
    def test_earlier_layers_still_make_exactly_the_same_predictions(self):
        p = W.run(F.load_frozen())["predictions"]
        q = p[p.version.isin(["layer1", "layer2_static", "layer2"])].sort_values(["plan_date", "version", "esn"])
        s = q[["esn", "plan_date", "version", "predicted"]].assign(
            plan_date=q.plan_date.dt.strftime("%Y-%m-%d"), predicted=q.predicted.dt.strftime("%Y-%m-%d"))
        digest = hashlib.sha256(s.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
        self.assertEqual(digest, GOLDEN_FROZEN_PREDICTIONS)


if __name__ == "__main__":
    unittest.main()
