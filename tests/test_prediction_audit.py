"""Regressions for prediction identity, legacy migration and scenario-scoped scoring."""
from datetime import date
from pathlib import Path
import sqlite3
import tempfile
import unittest

import pandas as pd
from svf.predlog import PredictionLog
from svf.service import analysis_scenario

TODAY = date(2026, 11, 15)


def forecast():
    return pd.DataFrame([dict(esn="DEMO-1", sv_date=date(2027, 5, 1),
                             sv_date_early=date(2027, 4, 1), sv_date_late=date(2027, 6, 1))])


def structure(prob=.6):
    return pd.DataFrame([dict(esn="DEMO-1", position_id="FAN", p_finding=prob, p_lo80=.3, p_hi80=.9)])


class PredictionAuditTests(unittest.TestCase):
    def test_invalid_plan_rolls_back_predictions_and_manifest(self):
        log = PredictionLog(":memory:")
        self.addCleanup(log.close)
        with self.assertRaises(ValueError):
            log.log_plan(forecast(), TODAY, "v", "bad", structure().assign(p_finding="invalid"))
        self.assertTrue(log.table().empty)
        self.assertTrue(log.scenarios().empty)

    def test_calibration_does_not_mix_scenarios_or_outcome_sources(self):
        log = PredictionLog(":memory:")
        self.addCleanup(log.close)
        for sid in ("a", "b"):
            log.log_plan(forecast(), TODAY, "v", sid, structure())
        rows = log.table().query("kind == 'structure_finding'")
        for r in rows.itertuples():
            log.record_finding_outcome(r.id, r.scenario_id == "a", "recorded" if r.scenario_id == "a" else "simulated")
        calibration = log.calibration()
        self.assertEqual(len(calibration), 2)
        self.assertEqual(set(calibration.source), {"recorded", "simulated"})
        self.assertEqual(set(calibration.observed_rate), {0, 1})

    def test_changed_window_and_scenario_survive_same_point_date(self):
        log = PredictionLog(":memory:")
        self.addCleanup(log.close)
        original = forecast()
        self.assertEqual(log.log_plan(original, TODAY, "v1", "a"), 1)
        changed = original.assign(sv_date_early=date(2027, 3, 1))
        self.assertEqual(log.log_plan(changed, TODAY, "v1", "a"), 1)
        self.assertEqual(log.log_plan(changed, TODAY, "v1", "b"), 1)
        self.assertEqual(log.log_plan(changed, TODAY, "v1", "b"), 0)
        self.assertEqual(len(log.table()), 3)

    def test_changed_probability_and_bounds_survive_same_finding_label(self):
        log = PredictionLog(":memory:")
        self.addCleanup(log.close)
        self.assertEqual(log.log_plan(forecast(), TODAY, "v1", "a", structure()), 2)
        self.assertEqual(log.log_plan(forecast(), TODAY, "v1", "a", structure(.7)), 1)
        bounds = structure(.7).assign(p_hi80=.95)
        self.assertEqual(log.log_plan(forecast(), TODAY, "v1", "a", bounds), 1)
        self.assertEqual(log.log_plan(forecast(), TODAY, "v1", "a", bounds), 0)

    def test_manifest_covers_baseline_stress_and_module_controls(self):
        one, manifest = analysis_scenario("base", ratings={"e": 1}, module_multipliers={"HPT": 1})
        reordered, _ = analysis_scenario("base", module_multipliers={"HPT": 1.0}, ratings={"e": 1.0})
        self.assertEqual(one, reordered)
        for base, controls in (("new", manifest["controls"]),
                               ("base", {"ratings": {"e": 1.2}, "module_multipliers": {"HPT": 1}}),
                               ("base", {"ratings": {"e": 1}, "module_multipliers": {"HPT": 1.2}})):
            self.assertNotEqual(one, analysis_scenario(base, **controls)[0])
        with self.assertRaises(ValueError):
            analysis_scenario("base", ratings={"e": float("nan")})

    def test_two_scenarios_keep_their_truth_after_reopening(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "log.sqlite")
            log = PredictionLog(path)
            for sid, actual in (("a", date(2027, 3, 1)), ("b", date(2027, 8, 1))):
                for version in ("layer1", "layer2"):
                    log.log_plan(forecast(), TODAY, version, sid, manifest={"stress": sid},
                                 truth_dates={"DEMO-1": actual})
            log.close()
            log = PredictionLog(path)
            try:
                self.assertEqual(log.simulate_outcomes(scenario_id="a"), 2)
                self.assertEqual(log.table().query("scenario_id == 'b'").source.isna().sum(), 2)
                self.assertEqual(log.simulate_outcomes(), 2)
                table = log.table()
                self.assertEqual(set(table.query("scenario_id == 'a'").observed), {"2027-03-01"})
                self.assertEqual(set(table.query("scenario_id == 'b'").observed), {"2027-08-01"})
                self.assertEqual(log.simulate_outcomes(), 0)
                self.assertEqual(log.summary().scenario_id.nunique(), 2)
            finally:
                log.close()

    def test_cross_scenario_truth_override_is_rejected_without_writes(self):
        log = PredictionLog(":memory:")
        self.addCleanup(log.close)
        for sid in ("a", "b"):
            log.log_plan(forecast(), TODAY, "v", sid)
        with self.assertRaises(ValueError):
            log.simulate_outcomes(truth_dates={"DEMO-1": TODAY})
        self.assertEqual(log.db.execute("SELECT COUNT(*) FROM outcomes").fetchone()[0], 0)

    def test_same_scenario_cannot_silently_change_manifest_or_truth(self):
        log = PredictionLog(":memory:")
        self.addCleanup(log.close)
        log.log_plan(forecast(), TODAY, "v", "a", manifest={"stress": 1})
        with self.assertRaises(ValueError):
            log.log_plan(forecast(), TODAY, "v2", "a", manifest={"stress": 2})
        with self.assertRaises(ValueError):
            log.log_plan(forecast(), TODAY, "v2", "a", manifest={"stress": 1}, truth_dates={"DEMO-1": TODAY})

    def test_corrections_preserve_history_and_invalid_source_is_atomic(self):
        log = PredictionLog(":memory:")
        self.addCleanup(log.close)
        log.log_plan(forecast(), TODAY, "v", "a")
        pid = int(log.table().iloc[0].id)
        log.record_visit_outcome(pid, date(2027, 4, 1), "simulated")
        log.record_visit_outcome(pid, date(2027, 5, 1), "recorded")
        self.assertEqual(log.db.execute("SELECT observed FROM outcome_history ORDER BY revision_id").fetchall(),
                         [("2027-04-01",), ("2027-05-01",)])
        self.assertEqual(log.table().iloc[0].source, "recorded")
        with self.assertRaises(sqlite3.IntegrityError):
            log.record_visit_outcome(pid, TODAY, "invalid")
        self.assertEqual(log.db.execute("SELECT COUNT(*) FROM outcome_history").fetchone()[0], 2)
        for sql in ("DELETE FROM outcome_history", "UPDATE outcome_history SET observed='bad'"):
            with self.assertRaises(sqlite3.IntegrityError):
                log.db.execute(sql)

    def test_legacy_migration_preserves_ids_outcomes_and_append_only_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "legacy.sqlite")
            db = sqlite3.connect(path)
            db.executescript("""
            CREATE TABLE predictions (id INTEGER PRIMARY KEY AUTOINCREMENT,made_on TEXT,plan_date TEXT,
            model_version TEXT,kind TEXT,subject TEXT,predicted TEXT,predicted_date TEXT,window_start TEXT,
            window_end TEXT,probability REAL,prob_lo REAL,prob_hi REAL,inputs_hash TEXT,
            UNIQUE(kind,subject,plan_date,model_version,predicted));
            CREATE TABLE outcomes(prediction_id INTEGER PRIMARY KEY REFERENCES predictions(id),recorded_on TEXT,
            source TEXT,observed TEXT,observed_date TEXT,observed_flag INTEGER,correct INTEGER,error_days REAL,brier REAL);
            INSERT INTO predictions VALUES(7,'2026-11-15','2026-11-15','v','shop_visit_date','DEMO-1',
            '2027-05-01','2027-05-01','2027-04-01','2027-06-01',NULL,NULL,NULL,'old');
            INSERT INTO outcomes VALUES(7,'2027-05-01','recorded','2027-05-01','2027-05-01',NULL,1,0,NULL);
            CREATE TRIGGER predictions_no_update BEFORE UPDATE ON predictions BEGIN SELECT RAISE(ABORT,'immutable'); END;
            CREATE TRIGGER predictions_no_delete BEFORE DELETE ON predictions BEGIN SELECT RAISE(ABORT,'immutable'); END;
            """)
            db.close()
            for _ in range(2):
                log = PredictionLog(path)
                try:
                    row = log.table().iloc[0]
                    self.assertEqual(row.id, 7)
                    self.assertEqual(row.source, "recorded")
                    self.assertEqual(row.scenario_id, "legacy:old")
                    self.assertEqual(log.db.execute("SELECT COUNT(*) FROM outcome_history").fetchone()[0], 1)
                    self.assertEqual(log.db.execute("PRAGMA foreign_key_check").fetchall(), [])
                    with self.assertRaises(sqlite3.IntegrityError):
                        log.db.execute("DELETE FROM predictions")
                finally:
                    log.close()


if __name__ == "__main__":
    unittest.main()
