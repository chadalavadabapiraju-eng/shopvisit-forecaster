import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("SVF_HEALTH_SOURCE", "synthetic")

import numpy as np
import pandas as pd

from svf import fiveyear as F
from svf import judge as J
from svf import walkforward as W


class JudgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = F.load_frozen()
        cls.res = W.run(cls.data)
        cls.case, cls.packet = J.prepare_year(cls.data, cls.res, 4)

    def good(self, choice="layer2"):
        return {"packet_sha256": J.packet_hash(self.packet),
                "decisions": [{"esn": e["esn"], "choice": choice, "confidence": "medium", "flag": "none",
                               "reason": "default to the refitted stress model"} for e in self.packet["engines"]]}

    # ---- the packet carries no outcomes and nothing from later years
    def test_packet_has_no_outcomes_and_only_forward_dates(self):
        text = json.dumps(self.packet)
        for word in ("actual", "deviation", "false_alarm", "hit_window"):
            self.assertNotIn(word, text)
        t = F.year_start(4)
        for e in self.packet["engines"]:
            self.assertLess(pd.Timestamp(e["last_visit"]), t)
            for c in e["candidates"].values():
                self.assertGreaterEqual(pd.Timestamp(c["date"]), t)
        years = {r["year"] for r in self.packet["track_record_of_earlier_years"]}
        self.assertEqual(years, {3})
        self.assertEqual(J.prepare_year(self.data, self.res, 3)[1]["track_record_of_earlier_years"], [])

    def test_packet_ignores_everything_after_the_checkpoint(self):
        d = {k: v.copy() for k, v in self.data.items()}
        fut = d["Visits"]["visit_date"] >= F.year_start(4)
        d["Visits"].loc[fut, "visit_date"] += pd.Timedelta(days=120)
        d["Visits"].loc[fut, "interval_cycles"] = 50
        # the track record only uses years before the checkpoint, so Year 4+ edits cannot reach it
        res2 = W.run(d)
        self.assertEqual(J.packet_hash(J.prepare_year(d, res2, 4)[1]), J.packet_hash(self.packet))

    def test_candidates_equal_the_frozen_walk_forward_predictions(self):
        p = self.res["predictions"]
        p = p[p.plan_date.dt.year == 2024]
        for ver, short in J.CANDIDATES.items():
            g = p[p.version == ver].set_index("esn")
            self.assertTrue((self.case.set_index("esn")[f"{short}_date"] == g["predicted"]).all(), ver)

    # ---- strict validation of what the judge session writes back
    def test_valid_decisions_pass(self):
        df = J.validate_decisions(self.good(), self.packet)
        self.assertEqual(len(df), len(self.packet["engines"]))

    def test_invalid_decisions_are_rejected(self):
        def bad(mutate):
            raw = self.good()
            mutate(raw)
            with self.assertRaises(ValueError):
                J.validate_decisions(raw, self.packet)
        bad(lambda r: r.update(packet_sha256="0" * 64))                              # wrong packet
        bad(lambda r: r["decisions"].pop())                                           # missing engine
        bad(lambda r: r["decisions"].append(dict(r["decisions"][0])))                 # duplicate
        bad(lambda r: r["decisions"][0].update(choice="2025-03-01"))                  # invented date
        bad(lambda r: r["decisions"][0].update(choice="layer3"))                      # unknown candidate
        bad(lambda r: r["decisions"][0].update(confidence="certain"))
        bad(lambda r: r["decisions"][0].update(flag="vibes"))
        bad(lambda r: r["decisions"][0].update(reason=""))
        bad(lambda r: r["decisions"][0].update(reason="x" * 241))
        bad(lambda r: r["decisions"][0].update(extra="field"))
        bad(lambda r: r["decisions"][0].update(esn="NOT-AN-ENGINE"))

    def test_judged_rows_take_the_chosen_candidates_date_and_window(self):
        raw = self.good("layer1")
        raw["decisions"][0]["choice"] = "layer2_static"
        j = J.judged(self.case, J.validate_decisions(raw, self.packet)).set_index("esn")
        c = self.case.set_index("esn")
        first = raw["decisions"][0]["esn"]
        self.assertEqual(j.loc[first, "predicted"], c.loc[first, "static_date"])
        other = raw["decisions"][1]["esn"]
        self.assertEqual((j.loc[other, "predicted"], j.loc[other, "window_late"]), (c.loc[other, "layer1_date"], c.loc[other, "layer1_late"]))

    # ---- fixed rules and scoring
    def test_fixed_rules(self):
        r = J.fixed_rules(self.case)
        a = r[r.version == "rule_layer2"].set_index("esn")["predicted"]
        self.assertTrue((a == self.case.set_index("esn")["layer2_date"]).all())
        m = r[r.version == "rule_median"].set_index("esn")["predicted"]
        row = self.case.iloc[0]
        dates = sorted([row.layer1_date, row.static_date, row.layer2_date])
        self.assertEqual(m[row.esn], dates[1])  # cohort not chosen -> three candidates, middle one

    def test_always_choosing_layer2_scores_exactly_like_layer2(self):
        s = J.score_year(self.case, J.validate_decisions(self.good(), self.packet), self.data, 4)
        mine = s[(s.version == "judge") & s.in_year].deviation_days.abs().mean()
        ref = self.res["scored"]
        ref = ref[(ref.plan_date.dt.year == 2024) & (ref.version == "layer2") & ref.in_year].deviation_days.abs().mean()
        self.assertAlmostEqual(mine, ref, places=6)

    def test_session_folder_holds_only_packet_hash_and_brief(self):
        with tempfile.TemporaryDirectory() as d:
            info = J.write_session_folder(Path(d), self.packet, 4)
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()), ["BRIEF.md", "packet_sha256.txt", "packet_year4.json"])
            self.assertEqual(info["sha256"], J.packet_hash(self.packet))
            self.assertIn("ONLY", (Path(d) / "BRIEF.md").read_text())


def fake_scored(judge_err, rule_err, n=30, seed=0):
    """Scored frames for three years with the given mean absolute errors for judge and both rules."""
    rng = np.random.default_rng(seed)
    out = {}
    for i, y in enumerate((3, 4, 5)):
        rows = []
        for k in range(n):
            base = rng.normal(0, 1)
            for ver, e in (("judge", judge_err[i]), ("rule_layer2", rule_err[i]), ("rule_median", rule_err[i])):
                rows.append({"esn": f"E{k}", "version": ver, "in_year": True,
                             "deviation_days": float(e * (1 + 0.05 * base) * (1 if k % 2 else -1))})
        out[y] = pd.DataFrame(rows)
    return out


class VerdictTests(unittest.TestCase):
    def test_clear_winner_is_adopted(self):
        v = J.verdict(fake_scored([60, 60, 60], [100, 100, 100]))
        self.assertTrue(v["adopt"])
        self.assertTrue(all(x["passes"] for x in v["vs"].values()))

    def test_tie_is_not_adopted(self):
        self.assertFalse(J.verdict(fake_scored([100, 100, 100], [100, 100, 100]))["adopt"])

    def test_winning_one_year_only_is_not_adopted(self):
        v = J.verdict(fake_scored([50, 120, 120], [100, 100, 100]))
        self.assertFalse(v["adopt"])
        self.assertEqual(v["vs"]["rule_layer2"]["years_won"], 1)

    def test_losing_is_not_adopted(self):
        self.assertFalse(J.verdict(fake_scored([130, 130, 130], [100, 100, 100]))["adopt"])


if __name__ == "__main__":
    unittest.main()


class RecordedJudgeRunTests(unittest.TestCase):
    """The three committed judge sessions: contract, tie to the packets, and the recorded verdict."""

    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1] / "reports" / "judge"
        cls.data = F.load_frozen()
        cls.res = W.run(cls.data)

    def test_committed_packets_match_what_the_code_regenerates(self):
        for y in (3, 4, 5):
            _, packet = J.prepare_year(self.data, self.res, y)
            on_disk = json.loads((self.root / f"packet_year{y}.json").read_text(encoding="utf-8"))
            # the manifest also records which code version made the packet; that part is allowed to differ
            for pk in (on_disk, packet):
                pk["manifest"].pop("code_sha256")
            self.assertEqual(J.packet_hash(on_disk), J.packet_hash(packet), f"year {y}")

    def test_committed_decisions_obey_the_contract_and_the_verdict_is_reproducible(self):
        scored = {}
        for y in (3, 4, 5):
            case, _ = J.prepare_year(self.data, self.res, y)
            # decisions are bound to the packet the judge actually saw (the committed file), whose
            # manifest records the code version of that day
            packet = json.loads((self.root / f"packet_year{y}.json").read_text(encoding="utf-8"))
            raw = json.loads((self.root / f"decisions_year{y}.json").read_text(encoding="utf-8"))
            dec = J.validate_decisions(raw, packet)
            self.assertEqual(len(dec), 80)
            scored[y] = J.score_year(case, dec, self.data, y)
        recorded = json.loads((self.root / "verdict.json").read_text(encoding="utf-8"))
        self.assertEqual(json.loads(json.dumps(J.verdict(scored))), recorded)
        self.assertFalse(recorded["adopt"])
