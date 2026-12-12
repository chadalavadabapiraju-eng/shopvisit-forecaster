import os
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

if __name__ == "__main__": unittest.main()
