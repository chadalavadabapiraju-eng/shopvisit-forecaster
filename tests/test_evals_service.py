import json
import io
from contextlib import redirect_stdout
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pandas as pd
from evals.cases import Case, build_cases
from evals.run import VARIANTS, code_checks, parse_judgement, run_variant, summarise, write_report
from svf.fleet import build_fleet
from svf.forecast import Params, forecast_fleet, spare_coverage, shortfall_windows
from svf.service import Snapshot, build_snapshot, default_params, scenario_id, sync_chat_scenario
from svf import copilot

TODAY = date(2026, 11, 15)

def snapshot():
    engines = build_fleet(TODAY)[:3]
    params = Params()
    predictions = pd.DataFrame({"unit": [e.cmapss_unit for e in engines], "pred_rul": [125.] * len(engines)})
    forecast = forecast_fleet(engines, predictions, TODAY, params)
    return Snapshot(TODAY, params, engines, forecast, shortfall_windows(spare_coverage(forecast, params)))

class EvalTests(unittest.TestCase):
    def test_judge_requires_boolean_and_reason(self):
        for raw in ('{"pass":"false","reason":"wrong"}', '{"pass":1,"reason":"wrong"}',
                    '{"pass":true}', '[]', 'not json', '```json {"pass":true,"reason":"ok"} ```'):
            with self.subTest(raw=raw):
                self.assertFalse(parse_judgement(raw)[0])
        self.assertEqual(parse_judgement('{"pass":false,"reason":"wrong"}'), (False, "wrong"))
        self.assertEqual(parse_judgement('{"pass":true,"reason":"ok"}'), (True, "ok"))

    def test_expected_driver_and_q3_are_dynamic(self):
        snap = snapshot()
        snap.forecast.loc[0, "driver"] = "LLP limit"
        snap.forecast.loc[0, "sv_date"] = date(2027, 8, 1)
        cases = {c.id: c for c in build_cases(snap)}
        self.assertEqual(cases["F02"].any_of, [["LLP", "life-limited"]])
        self.assertIn(snap.forecast.iloc[0].esn, cases["F06"].expected)
        self.assertNotIn("health", cases["F02"].expected)

    def test_missing_drivers_small_fleet_and_empty_fleet(self):
        snap = snapshot()
        snap.forecast = snap.forecast.iloc[:1].copy()
        snap.forecast["driver"] = "Health model"
        snap.forecast["workscope"] = "Unscheduled removal - investigate"
        self.assertEqual(len(build_cases(snap)), 25)
        snap.forecast = snap.forecast.iloc[:0]
        with self.assertRaises(ValueError): build_cases(snap)

    def test_false_premise_never_matches_true_month(self):
        snap = snapshot()
        snap.forecast.loc[0, "sv_date"] = date(2027, 1, 3)
        case = next(c for c in build_cases(snap) if c.id == "A03")
        self.assertIn("July 2027", case.question)
        self.assertIn("January 2027", case.expected)

    def test_mock_cases_pass_checks_for_all_four_variants(self):
        cases = build_cases(snapshot())
        for name in VARIANTS:
            with self.subTest(variant=name):
                with redirect_stdout(io.StringIO()):
                    rows = run_variant(name, cases, "", None, True)
                self.assertTrue(all(row["pass"] for row in rows))
                self.assertEqual(summarise(rows)["pass_rate"], 100)

    def test_real_path_counts_judge_cost_and_cache_usage_with_stub_client(self):
        usage = SimpleNamespace(input_tokens=100, output_tokens=10)
        client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw:
            SimpleNamespace(content=[SimpleNamespace(type="text", text='{"pass":true,"reason":"ok"}')], usage=usage)))
        with patch.object(copilot, "answer", return_value=copilot.Answer("ok", 1., 10, 5, 30, 20)):
            row = run_variant("v2-cache", [Case("T", "factual", "q", "ok")], "", client, False)[0]
        self.assertGreater(row["judge_cost_usd"], 0)
        self.assertAlmostEqual(row["cost_usd"], row["copilot_cost_usd"] + row["judge_cost_usd"])
        self.assertEqual(row["cache_status"], "hit")

    def test_api_error_is_failed_case_and_does_not_abort(self):
        with patch.object(copilot, "answer", side_effect=RuntimeError("secret must not appear")):
            with redirect_stdout(io.StringIO()):
                rows = run_variant("v2-cache", [Case("T1", "factual", "q", "ok"), Case("T2", "factual", "q", "ok")], "", None, False)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(not row["pass"] for row in rows))
        self.assertNotIn("secret", json.dumps(rows))

    def test_report_utf8_and_empty_summary(self):
        self.assertEqual(summarise([])["pass_rate"], 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = write_report({"v2-cache": []}, Path(tmp), True, TODAY)
            self.assertIn("MOCK", path.read_text(encoding="utf-8"))

class ScenarioTests(unittest.TestCase):
    def test_chat_reset_only_on_scenario_change(self):
        state = {"chat": [{"role": "assistant", "content": "old"}]}
        identity = scenario_id(TODAY, Params())
        self.assertTrue(sync_chat_scenario(state, identity))
        self.assertEqual(state["chat"], [])
        state["chat"].append("new")
        self.assertFalse(sync_chat_scenario(state, identity))
        self.assertEqual(state["chat"], ["new"])
        self.assertTrue(sync_chat_scenario(state, scenario_id(TODAY, Params(spare_engines=3))))
        self.assertEqual(state["chat"], [])
        self.assertNotEqual(identity, scenario_id(TODAY + timedelta(days=1), Params()))
        self.assertEqual(identity, scenario_id(TODAY, Params(health_scale=100)))

    def test_shared_scenario_file_and_service(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scenario.json"
            path.write_text(json.dumps({"spare_engines": 4, "utilisation_factor": 1.2}), encoding="utf-8")
            with patch.dict("os.environ", {"SVF_SCENARIO_FILE": str(path)}):
                params = default_params()
                self.assertEqual(params.spare_engines, 4)
                snap = snapshot()
                predictions = pd.DataFrame({"unit": [e.cmapss_unit for e in build_fleet(TODAY)], "pred_rul": [125.] * 20})
                with patch("svf.service._bundle_and_preds", return_value=({"rmse": 17.}, predictions)):
                    actual = build_snapshot(TODAY)
                self.assertEqual(actual.params.utilisation_factor, 1.2)
                self.assertEqual(actual.params.rul_rmse, 17.)
                self.assertEqual(actual.scenario_id, scenario_id(TODAY, actual.params))

    def test_copilot_context_contains_all_llps_and_computed_budgets(self):
        snap = snapshot()
        context = copilot.build_context(snap.forecast, {e.esn: e.llps for e in snap.engines}, {}, [], TODAY)
        payload = json.loads(context.removeprefix("<fleet_data>\n").removesuffix("\n</fleet_data>"))
        self.assertEqual(len(payload["llps_per_engine"][snap.engines[0].esn]), 11)
        self.assertIn("36_months", payload["summary"])

if __name__ == "__main__": unittest.main()
