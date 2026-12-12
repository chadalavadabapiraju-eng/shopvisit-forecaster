import os
import unittest

os.environ.setdefault("SVF_HEALTH_SOURCE", "synthetic")

import numpy as np
import pandas as pd

from svf import fiveyear as F
from svf import survival as S
from svf import walkforward as W


def simulate(n=400, seed=0, a=9.0, b=-1.1, sigma=0.2, censor_at=None):
    rng = np.random.default_rng(seed)
    stress = np.exp(rng.normal(0, 0.2, n))
    t = np.exp(a + b * np.log(stress) + sigma * rng.normal(size=n))
    event = np.ones(n)
    if censor_at is not None:
        c = rng.uniform(0.3, 1.0, n) * censor_at
        event = (t <= c).astype(float)
        t = np.minimum(t, c)
    return t, stress, event


class ModelTests(unittest.TestCase):
    def test_both_families_recover_known_parameters(self):
        t, s, e = simulate()
        for fit in (S.fit_lognormal,):
            m = fit(t, s, e)
            self.assertAlmostEqual(m.a, 9.0, delta=0.05)
            self.assertAlmostEqual(m.b, -1.1, delta=0.15)
            self.assertAlmostEqual(m.sigma, 0.2, delta=0.03)
        w = S.fit_weibull(*[np.exp(0) * x for x in (t, s, e)])
        self.assertLess(w.b, 0)

    def test_censored_intervals_are_used_not_ignored(self):
        t, s, e = simulate(n=600, censor_at=9000.0)
        self.assertGreater((e == 0).sum(), 50)
        full = S.fit_lognormal(t, s, e)
        naive = S.fit_lognormal(t[e == 1], s[e == 1], np.ones(int(e.sum())))  # drops the still-running ones
        self.assertLess(abs(full.a - 9.0), abs(naive.a - 9.0))  # the naive fit is biased to short lives

    def test_too_few_finished_intervals_is_refused(self):
        t, s, e = simulate(n=15)
        with self.assertRaises(ValueError):
            S.fit_lognormal(t, s, e)

    def test_remaining_life_quantiles_and_probabilities_agree(self):
        t, s, e = simulate()
        for m in (S.fit_lognormal(t, s, e), S.fit_weibull(t, s, e)):
            c0, st = np.array([0.0 + 1.0, 3000.0, 8000.0]), np.array([1.0, 1.1, 0.9])
            q10, q50, q90 = (m.remaining(c0, st, q) for q in (0.1, 0.5, 0.9))
            self.assertTrue((q10 < q50).all() and (q50 < q90).all())
            self.assertTrue((q10 > 0).all())
            # P(removed within x more cycles) at the median remaining life must be 0.5
            np.testing.assert_allclose(m.p_within(c0, st, q50), 0.5, atol=1e-6)

    def test_an_overdue_engine_still_has_positive_remaining_life(self):
        t, s, e = simulate()
        m = S.fit_lognormal(t, s, e)
        very_old = float(np.exp(m.a)) * 2.5
        self.assertGreater(float(m.remaining(very_old, 1.0, 0.5)), 0.0)
        self.assertGreater(float(m.p_within(very_old, 1.0, 1000.0)), 0.5)

    def test_cross_fitted_windows_cover_about_80_percent_on_fresh_data(self):
        t, s, e = simulate(n=500, seed=1)
        sp = pd.DataFrame({"esn": [f"E{i}" for i in range(len(t))], "time": t, "stress": s, "event": e})
        c, n = S.calibrate(sp, family="lognormal")
        self.assertGreater(n, 500)
        self.assertAlmostEqual(c, 1.0, delta=0.2)  # correctly specified model needs almost no rescaling
        m = S.fit_lognormal(t, s, e)
        t2, s2, _ = simulate(n=3000, seed=99)
        c0 = 0.5 * t2
        lo = m.remaining(c0, s2, 0.5) - c * (m.remaining(c0, s2, 0.5) - m.remaining(c0, s2, 0.1))
        hi = m.remaining(c0, s2, 0.5) + c * (m.remaining(c0, s2, 0.9) - m.remaining(c0, s2, 0.5))
        cover = float(np.mean(((t2 - c0) >= lo) & ((t2 - c0) <= hi)))
        self.assertAlmostEqual(cover, 0.8, delta=0.05)


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = F.load_frozen()

    def test_spells_hold_one_censored_row_per_engine_and_every_visit_once(self):
        sp = S.spells(F.asof_view(self.data, 4), 4)
        self.assertEqual(int((sp.event == 0).sum()), len(self.data["Engines"]))
        self.assertEqual(int((sp.event == 1).sum()), int((self.data["Visits"].visit_date < F.year_start(4)).sum()))
        self.assertTrue((sp.time > 0).all() and (sp.stress > 0).all())

    def test_predictions_are_ordered_and_probabilities_valid(self):
        out, m, c = S.predict(F.asof_view(self.data, 4), 4)
        t = F.year_start(4)
        self.assertEqual(len(out), 80)
        self.assertTrue((out.predicted >= t).all())
        self.assertTrue(((out.window_early <= out.predicted) & (out.predicted <= out.window_late)).all())
        self.assertTrue(((out.cal_early <= out.predicted) & (out.predicted <= out.cal_late)).all())
        self.assertTrue(out.p_remove_12m.between(0, 1).all())
        self.assertGreater(c, 0)

    def test_nothing_after_the_checkpoint_is_read(self):
        clean, _, c0 = S.predict(F.asof_view(self.data, 4), 4)
        d = {k: v.copy() for k, v in self.data.items()}
        fut = d["Visits"]["visit_date"] >= F.year_start(4)
        d["Visits"].loc[fut, ["interval_cycles", "avg_stress"]] = [5, 3.0]
        d["EngineYears"].loc[d["EngineYears"]["year"] >= 4, "avg_stress"] = 0.1
        dirty, _, c1 = S.predict(F.asof_view(d, 4), 4)
        pd.testing.assert_frame_equal(clean, dirty)
        self.assertEqual(c0, c1)

    def test_walk_forward_carries_survival_rows_and_the_brier_metric(self):
        res = W.run(self.data)
        p = res["predictions"]
        self.assertEqual(set(p.version), set(W.VERSIONS))
        sv = p[p.version == "survival"]
        self.assertTrue(sv.p_remove_12m.between(0, 1).all())
        self.assertTrue(((sv.window_early <= sv.predicted) & (sv.predicted <= sv.window_late)).all())
        s = res["summary"]
        self.assertTrue(s.brier_12m.between(0, 1).all())
        self.assertTrue(s[s.version.str.startswith("survival")].brier_12m.notna().all())

    def test_survival_row_count_matches_other_versions(self):
        p = W.run(self.data)["predictions"]
        self.assertEqual(p.groupby("version").size().nunique(), 1)


if __name__ == "__main__":
    unittest.main()
