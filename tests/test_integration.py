import json
import os
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from svf import rul_model
from svf.service import build_snapshot

@unittest.skipUnless(os.environ.get("SVF_TEST_CMAPSS") == "1", "Optional NASA artifacts are not distributed")
class ModelTests(unittest.TestCase):
    def test_shipped_model_manifest_and_predictions(self):
        bundle = rul_model.load_bundle()
        predictions = rul_model.predict_test_units(bundle)
        self.assertEqual(len(predictions), 100)
        self.assertTrue(predictions.pred_rul.between(0, 125).all())
        self.assertLess(bundle["rmse"], 25)

    def test_missing_manifest_does_not_train(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(rul_model, "MANIFEST_PATH", Path(tmp) / "missing.json"), patch.object(rul_model, "train") as train:
            with self.assertRaisesRegex(RuntimeError, "manifest missing"):
                rul_model.load_bundle()
            train.assert_not_called()

    def test_corrupt_artifact_rejected_before_unpickling(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "model.joblib"
            artifact.write_bytes(b"changed artifact")
            with patch.object(rul_model, "MODEL_PATH", artifact), patch.object(rul_model.joblib, "load") as load:
                with self.assertRaisesRegex(RuntimeError, "artifact_sha256 mismatch"):
                    rul_model.load_bundle()
                load.assert_not_called()

    def test_runtime_mismatch_rejected_before_unpickling(self):
        with patch.object(rul_model, "runtime_versions", return_value={"python": "wrong"}), patch.object(rul_model.joblib, "load") as load:
            with self.assertRaisesRegex(RuntimeError, "runtime mismatch"):
                rul_model.load_bundle()
            load.assert_not_called()

class MCPTests(unittest.TestCase):
    def test_summary_uses_same_scenario_as_service_and_json_serializes(self):
        from mcp_server import server
        with patch.dict("os.environ", {"SVF_PLAN_DATE": "2026-11-15", "SVF_SCENARIO_FILE": ""}):
            actual = server.get_fleet_summary()
            expected = build_snapshot(date(2026, 11, 15))
            self.assertEqual(actual["scenario_id"], expected.scenario_id)
            self.assertEqual(len(server.list_engines()), 20)
            esn = expected.forecast.iloc[0].esn
            row = server.get_engine_forecast(esn)
            self.assertEqual(row["sv_date"], str(expected.forecast.iloc[0].sv_date))
            self.assertIn("Scenario range", row["window_basis"])
            self.assertEqual(len(server.get_llp_status(esn)["parts"]), 11)
            json.dumps(actual, allow_nan=False)
            json.dumps(server.get_spare_shortfalls(), allow_nan=False)
            due = server.find_engines_due("2026-11-15", "2036-11-15")
            self.assertEqual(due["count"], 20)

    def test_refreshes_on_date_and_shared_file_changes(self):
        from mcp_server import server
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scenario.json"
            path.write_text('{"spare_engines": 1}', encoding="utf-8")
            with patch.dict("os.environ", {"SVF_PLAN_DATE": "2026-11-15", "SVF_SCENARIO_FILE": str(path)}):
                first = server.snap()
                path.write_text('{"spare_engines": 4}', encoding="utf-8")
                second = server.snap()
                self.assertNotEqual(first.scenario_id, second.scenario_id)
                self.assertEqual(second.params.spare_engines, 4)
                with patch.dict("os.environ", {"SVF_PLAN_DATE": "2026-11-16"}):
                    third = server.snap()
                self.assertNotEqual(second.scenario_id, third.scenario_id)

if __name__ == "__main__": unittest.main()
