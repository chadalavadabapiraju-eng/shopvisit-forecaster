import os
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from streamlit.testing.v1 import AppTest

class AppTests(unittest.TestCase):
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
