"""Validate the judge sessions' decisions, score them against the fixed rules, give the verdict.

Usage: python scripts/score_judge.py [folder holding decisions_yearN.json; default reports/judge]
Writes reports/judge/verdict.json and reports/judge_results.xlsx. Decisions are never edited.
"""
import json
import sys
from pathlib import Path

import pandas as pd

from svf import judge as J
from svf import walkforward as W
from svf.fiveyear import load_frozen

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "reports" / "judge"
    data = load_frozen()
    res = W.run(data)
    scored, rows, decided = {}, [], []
    for y in (3, 4, 5):
        case, packet = J.prepare_year(data, res, y)
        shown = folder / f"packet_year{y}.json"  # the packet the judge saw is the one decisions are bound to
        if shown.exists():
            packet = json.loads(shown.read_text(encoding="utf-8"))
        raw = json.loads((folder / f"decisions_year{y}.json").read_text(encoding="utf-8"))
        dec = J.validate_decisions(raw, packet)  # raises on any deviation from the contract
        scored[y] = J.score_year(case, dec, data, y)
        decided.append(dec.assign(year=y))
        s = W.summarise(scored[y].assign(in_year=scored[y]["in_year"]), y)
        rows.append(s)
    summary = pd.concat(rows, ignore_index=True)
    summary = summary[["year", "version", "removals_in_year", "mae_days", "median_abs_days", "bias_days", "window_hit_rate"]]
    verdict = J.verdict(scored)
    conf = J.by_confidence(scored)
    choices = pd.concat(decided).groupby(["year", "choice"]).size().unstack(fill_value=0)
    (folder / "verdict.json").write_text(json.dumps(verdict, indent=1), encoding="utf-8")
    out = root / "reports" / "judge_results.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        summary.to_excel(xw, sheet_name="Summary", index=False)
        conf.to_excel(xw, sheet_name="ConfidenceCheck", index=False)
        choices.reset_index().to_excel(xw, sheet_name="Choices", index=False)
        pd.concat(decided).to_excel(xw, sheet_name="Decisions", index=False)
    print(summary.to_string(index=False)); print(conf.to_string(index=False)); print(choices.to_string())
    print(json.dumps(verdict, indent=1))
