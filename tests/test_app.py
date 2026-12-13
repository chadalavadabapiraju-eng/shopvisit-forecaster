import os
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from streamlit.testing.v1 import AppTest

class AppTests(unittest.TestCase):
    def test_engine_support_confirms_persists_and_reloads_reservations(self):
        import pandas as pd
        from dataclasses import replace
        from datetime import timedelta
        from svf import support
        from svf.service import build_snapshot
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "support.json"
            with patch.dict(os.environ, {"SVF_PLAN_DATE": "2026-11-15", "SVF_SCENARIO_FILE": "",
                                         "SVF_HEALTH_SOURCE": "synthetic", "SVF_SUPPORT_FILE": str(path)}):
                snap = build_snapshot()
                records = support.demo_config(snap.forecast, snap.today)
                revision = support.save_config(path, records, None)
                app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=90).run()
                def plan_frame():
                    self.assertEqual(len(app.exception), 0, str(app.exception))
                    return next(d.value for d in app.dataframe if "allocated_esn" in d.value.columns)
                self.assertEqual(plan_frame().query("obligation == 'specific'").iloc[0].status, "gap")
                records["leases"] = [replace(records["leases"][0], return_date=
                    pd.Timestamp(snap.forecast.iloc[0].sv_date_early).date()-timedelta(days=30))]
                support.save_config(path, records, revision)
                next(b for b in app.button if b.label == "Reload saved engine-support records").click().run()
                self.assertEqual(plan_frame().query("obligation == 'specific'").iloc[0].status, "proposed")
                next(b for b in app.button if b.label == "Confirm proposed engine reservations").click().run()
                saved, _ = support.load_config(path)
                self.assertGreater(len(saved["reservations"]), 0)
                self.assertEqual(set(plan_frame().query("status != 'gap'").status), {"confirmed"})
                # Reopening uses the saved commitments, rather than creating new copies.
                app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=90).run()
                self.assertEqual(set(plan_frame().query("status != 'gap'").status), {"confirmed"})
                self.assertTrue(next(b for b in app.button if b.label == "Confirm proposed engine reservations").disabled)

    def test_stress_logging_keeps_scenarios_separate_and_does_not_reuse_session_truth(self):
        from svf.predlog import PredictionLog
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "audit.sqlite")
            with patch.dict(os.environ, {"SVF_PLAN_DATE": "2026-11-15", "SVF_SCENARIO_FILE": "",
                                         "SVF_HEALTH_SOURCE": "synthetic", "SVF_PREDICTION_LOG": path}):
                app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60).run()
                def click(label):
                    next(b for b in app.button if b.label == label).click().run()
                    self.assertEqual(len(app.exception), 0, str(app.exception))
                click("Log layer 1 and layer 2 predictions")
                next(s for s in app.slider if s.label.startswith("Fleet-wide stress change")).set_value(1.2).run()
                click("Log layer 1 and layer 2 predictions")
                # A stale value from the previous app version must have no influence.
                app.session_state["stress_truth"] = {"DEMO-890100": "1900-01-01"}
                click("Simulate outcomes (demo only)")
                log = PredictionLog(path)
                try:
                    self.assertEqual(len(log.table()), 80)
                    self.assertEqual(log.table().scenario_id.nunique(), 2)
                    self.assertEqual(len(log.history()), 80)
                    for manifest_json in log.scenarios().manifest_json:
                        controls = json.loads(manifest_json)["controls"]
                        self.assertEqual(controls["planning_date"], "2026-11-15")
                        self.assertEqual(controls["health_source"], "synthetic")
                        self.assertEqual(controls["baseline_parameters"]["build_goal_cycles"], 10000)
                    self.assertNotIn("1900-01-01", set(log.table().observed))
                    self.assertTrue(log.table().groupby(["scenario_id", "subject"])["observed"].nunique().eq(1).all())
                finally:
                    log.close()

    def test_app_loads_and_changed_assumptions_clear_chat(self):
        with patch.dict(os.environ, {"SVF_PLAN_DATE": "2026-11-15", "SVF_SCENARIO_FILE": ""}):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=45).run()
            self.assertEqual(len(app.exception), 0, str(app.exception))
            old_id = app.session_state["scenario_id"]
            app.session_state["chat"] = [{"role": "assistant", "content": "stale scenario answer"}]
            slider = next(s for s in app.slider if s.label == "Spare engines")
            slider.set_value(3).run()
            self.assertEqual(len(app.exception), 0, str(app.exception))
            self.assertNotEqual(app.session_state["scenario_id"], old_id)
            self.assertEqual(app.session_state["chat"], [])

    def test_imported_scenario_preserves_precision_and_reloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"scenario.json"
            assumptions={"utilisation_factor":1.23456,"health_scale":76.5,"spare_engines":6}
            path.write_text(json.dumps(assumptions),encoding="utf-8")
            with patch.dict(os.environ,{"SVF_PLAN_DATE":"2026-11-15","SVF_SCENARIO_FILE":str(path)}):
                app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=45).run()
                self.assertEqual(len(app.exception),0,str(app.exception))
                from svf.service import build_snapshot
                expected=build_snapshot()
                self.assertEqual(app.session_state["scenario_id"],expected.scenario_id)
                path.write_text(json.dumps({**assumptions,"spare_engines":7}),encoding="utf-8")
                app.run()
                self.assertEqual(len(app.exception),0,str(app.exception))
                self.assertEqual(app.session_state["scenario_id"],build_snapshot().scenario_id)

    def test_copilot_errors_do_not_expose_raw_provider_message(self):
        with patch.dict(os.environ,{"SVF_PLAN_DATE":"2026-11-15","SVF_SCENARIO_FILE":"","ANTHROPIC_API_KEY":"test-placeholder"}):
            app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=45).run()
            with patch("svf.copilot.stream_answer",side_effect=RuntimeError("private-provider-payload")):
                button=next(b for b in app.button if b.label.startswith("Which engines are due"))
                button.click().run()
            self.assertEqual(len(app.exception),0,str(app.exception))
            self.assertEqual(app.session_state["chat"],[])
            self.assertTrue(len(app.error))
            self.assertNotIn("private-provider-payload",str([e.value for e in app.error]))

if __name__ == "__main__": unittest.main()
