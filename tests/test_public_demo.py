import hashlib
import io
import unittest
import zipfile
from unittest.mock import patch
from svf.health import health_bundle, health_predictions, health_features, health_source
from svf.service import build_snapshot
from scripts.import_cmapss import read_verified_files

class PublicDemoTests(unittest.TestCase):
    def test_synthetic_mode_never_loads_research_model(self):
        with patch("svf.rul_model.load_bundle", side_effect=AssertionError("NASA model must not load")):
            snap = build_snapshot()
            self.assertEqual(snap.source, "synthetic")
            self.assertEqual(len(snap.forecast), 20)
            bundle = health_bundle("synthetic")
            self.assertNotIn("model", bundle)
            self.assertIn("Assumed", bundle["uncertainty_basis"])
            self.assertEqual(len(health_predictions("synthetic")), 20)
            self.assertEqual(len(health_features("synthetic")), 2000)

    def test_unknown_source_fails(self):
        with patch.dict("os.environ", {"SVF_HEALTH_SOURCE": "wrong"}):
            with self.assertRaises(ValueError): health_source()

    def test_snapshot_identity_keeps_its_original_source(self):
        snap = build_snapshot()
        original = snap.scenario_id
        with patch.dict("os.environ", {"SVF_HEALTH_SOURCE": "cmapss"}):
            self.assertEqual(snap.scenario_id, original)

    def test_whitelisted_nested_archive_import(self):
        inner, outer = io.BytesIO(), io.BytesIO()
        raw = b"synthetic test bytes, not NASA data"
        with zipfile.ZipFile(inner, "w") as archive:
            archive.writestr("sub/train_FD001.txt", raw)
            archive.writestr("../../unwanted.txt", b"ignored")
        with zipfile.ZipFile(outer, "w") as archive:
            archive.writestr("nested/CMAPSSData.zip", inner.getvalue())
        expected = {"train_FD001.txt": hashlib.sha256(raw).hexdigest()}
        self.assertEqual(read_verified_files(outer.getvalue(), expected), {"train_FD001.txt": raw})
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            read_verified_files(outer.getvalue(), {"train_FD001.txt": "wrong"})

if __name__ == "__main__": unittest.main()
