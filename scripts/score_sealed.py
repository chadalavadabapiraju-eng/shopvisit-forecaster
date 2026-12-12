"""Score the survival model on the sealed holdout, ONCE.

Acceptance rules, written BEFORE the sealed file existed (all pooled over Years 3-5):
  1. Brier score of "removed within 12 months" for ``survival`` is lower than for ``layer2``
     (layer2's hard yes/no from its date). This uses every engine, so no censoring problem.
  2. ``survival_cal`` windows cover between 65% and 95% of removals that happened (nominal 80%).
  3. ``survival`` date error (MAE on removals inside the year) is no worse than 1.10 x layer2's.
The usage log (data/sealed_holdout.usage.json) records every scoring with the code hash; a
second scoring needs --burn and is recorded as a burn.
Usage: python scripts/score_sealed.py --confirm-once   (or --burn for a repeat)
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from svf import casefile
from svf import walkforward as W
from svf.fiveyear import data_hash, load_frozen

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "data" / "sealed_holdout.xlsx"
USAGE = ROOT / "data" / "sealed_holdout.usage.json"
RULES = {"brier_survival_below_layer2": True, "coverage_between": [0.65, 0.95], "mae_ratio_max": 1.10}

if __name__ == "__main__":
    used = json.loads(USAGE.read_text()) if USAGE.exists() else []
    if "--confirm-once" not in sys.argv and "--burn" not in sys.argv:
        sys.exit("Refusing: pass --confirm-once for the first scoring or --burn for a repeat.")
    if used and "--burn" not in sys.argv:
        sys.exit(f"The sealed holdout was already scored {len(used)} time(s); a repeat needs --burn and is logged as a burn.")
    data = load_frozen(PATH)
    res = W.run(data)
    s = res["summary"]
    pooled = s.groupby("version").apply(lambda g: pd.Series({
        "removals": g["removals_in_year"].sum(),
        "mae": (g["mae_days"] * g["removals_in_year"]).sum() / g["removals_in_year"].sum(),
        "coverage": (g["window_hit_rate"] * g["removals_in_year"]).sum() / g["removals_in_year"].sum(),
        "brier_12m": g["brier_12m"].mean()}), include_groups=False).round(3)
    checks = {
        "brier_survival_below_layer2": bool(pooled.loc["survival", "brier_12m"] < pooled.loc["layer2", "brier_12m"]),
        "coverage_survival_cal_in_range": bool(RULES["coverage_between"][0] <= pooled.loc["survival_cal", "coverage"] <= RULES["coverage_between"][1]),
        "mae_within_ratio": bool(pooled.loc["survival", "mae"] <= RULES["mae_ratio_max"] * pooled.loc["layer2", "mae"]),
    }
    out = {"rules": RULES, "pooled": json.loads(pooled.to_json(orient="index")), "checks": checks,
           "all_passed": all(checks.values()), "data_sha256": data_hash(data), "code_sha256": casefile.code_hash(),
           "per_year": json.loads(s[["year", "version", "removals_in_year", "mae_days", "window_hit_rate", "brier_12m"]].to_json(orient="records"))}
    out["results_sha256"] = hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()
    used.append({"use": len(used) + 1, "burn": bool(used), "code_sha256": out["code_sha256"], "results_sha256": out["results_sha256"]})
    USAGE.write_text(json.dumps(used, indent=1))
    (ROOT / "reports" / "sealed_result.json").write_text(json.dumps(out, indent=1))
    print(pooled.to_string()); print(json.dumps(checks)); print("ALL PASSED" if out["all_passed"] else "NOT ALL PASSED")
