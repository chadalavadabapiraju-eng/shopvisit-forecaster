"""Export reproducible public synthetic fixtures; never read or rescore the holdout."""
from datetime import date
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd
from svf.service import build_snapshot
from svf.forecast import Params, params_dict, spare_coverage
from svf.history import PART_MASTER, build_visit_history, build_log_cards
from svf.health import health_predictions, health_features
from svf.fiveyear import load_frozen


def export():
    out = ROOT / "artifacts" / "demo-data"
    out.mkdir(parents=True, exist_ok=True)
    snap = build_snapshot(date(2026, 11, 15), Params())
    if snap.source != "synthetic":
        raise ValueError("Set SVF_HEALTH_SOURCE=synthetic for the public data pack")
    fleet = pd.DataFrame([{k: getattr(e, k) for k in (
        "esn", "aircraft", "position", "csn", "tsn", "cslsv", "last_sv",
        "cycles_per_month", "cmapss_unit", "egt_after_sv")} for e in snap.engines])
    visits = build_visit_history(snap.engines, snap.today)
    frames = {
        "fleet": fleet,
        "llp_inputs": pd.concat([e.llps.assign(esn=e.esn) for e in snap.engines], ignore_index=True),
        "egt_history": pd.concat([e.egt_history.assign(esn=e.esn) for e in snap.engines], ignore_index=True),
        "health_fixtures": health_predictions("synthetic"),
        "health_sensor_curves": health_features("synthetic"),
        "visit_history": visits,
        "inspection_log_cards": build_log_cards(visits),
        "part_master": PART_MASTER,
        "baseline_forecast_OUTPUT": snap.forecast,
        "spare_coverage_OUTPUT": spare_coverage(snap.forecast, snap.params),
    }
    frames.update({"frozen_" + key: value for key, value in load_frozen().items()})
    descriptions = {
        "esn": "Fictional engine serial number; join key, not an actual asset identifier.",
        "aircraft": "Fictional aircraft registration.", "position": "Engine position on aircraft.",
        "csn": "Flight cycles since new (illustrative).", "tsn": "Flight hours since new (illustrative).",
        "cslsv": "Cycles since last shop visit.", "last_sv": "Last shop visit date.",
        "cycles_per_month": "Assumed average monthly engine utilisation.",
        "cmapss_unit": "Synthetic health feed ID in public mode; not evidence of NASA data inclusion.",
        "pred_rul": "Authored remaining useful life in simulated cycles, not a fitted prediction.",
        "remaining": "Illustrative LLP cycles remaining now.", "life_limit": "Illustrative LLP cycle limit.",
        "part_csn": "Cycles used by the part.", "list_price_usd_m": "Illustrative part price in USD millions.",
        "egt_margin_c": "Synthetic exhaust gas temperature margin in degrees Celsius.",
        "actual_cost_usd_m": "Synthetic historical cost in USD millions; not a real invoice.",
        "stress": "Authored operating-stress multiplier; 1 is typical.",
        "finding": "Fabricated inspection finding: 1 yes, 0 no.",
        "labour_hours": "Fabricated inspection/repair labour hours.",
        "interval_cycles": "Cycles in the on-wing interval ending at the visit.",
        "interval_complete": "Whether the complete prior interval was observed.",
        "sv_date": "Calculated next shop-visit date, not an observed outcome.",
        "sv_date_early": "Heuristic early scenario date.", "sv_date_late": "Heuristic late scenario date.",
        "unit": "Synthetic health feed ID.", "cycle": "Simulated health observation index.",
    }
    dictionary = []
    for name, frame in frames.items():
        frame.to_csv(out / (name + ".csv"), index=False, lineterminator="\n")
        for col in frame.columns:
            explanation = descriptions.get(col)
            if explanation is None:
                if col.startswith("s") and (col[1:].isdigit() or col.endswith("_mean")):
                    explanation = "Mathematical synthetic sensor channel in arbitrary units; _mean is a ten-cycle rolling mean."
                else:
                    explanation = col.replace("_", " ") + "; see the source module listed in README for calculation and units."
            dictionary.append({"file": name + ".csv", "column": col, "dtype": str(frame[col].dtype), "meaning": explanation})
    pd.DataFrame(dictionary).to_csv(out / "data_dictionary.csv", index=False)
    for name in ("five_year_history.xlsx", "five_year_history.sha256"):
        shutil.copy2(ROOT / "data" / name, out / name)
    (out / "scenario.json").write_text(json.dumps({"planning_date": str(snap.today), "health_source": snap.source,
        "scenario_id": snap.scenario_id, "params": params_dict(snap.params),
        "seeds": {"fleet": 42, "visit_history": 7, "log_cards": 11, "frozen_history": 2024}}, indent=2))
    inventory = "\n".join(f"- {name}.csv: {len(frame)} rows, {len(frame.columns)} columns" for name, frame in frames.items())
    (out / "README.md").write_text("""# Synthetic demo and regression-data pack

All rows are fictional and authored/generated by this project. No customer records,
NASA measurements or trained NASA model artifacts are included. Original synthetic
fixtures use the repository MIT license; LICENSE is included.

Start with fleet.csv (20 engines), then join llp_inputs.csv and egt_history.csv by esn.
Join inspection_log_cards.csv to part_master.csv by position_id, and to visit_history.csv
by (esn, visit_date). No new fleet upload screen exists: the app currently calls builders
in svf/fleet.py and svf/history.py. CSVs let you inspect those exact generated fixtures.

Files named OUTPUT are calculations, not training inputs or observed truth. The fixed
planning date is 2026-11-15; assumptions and seeds are in scenario.json. Reproduce with:
SVF_HEALTH_SOURCE=synthetic python scripts/export_demo_data.py
(In PowerShell set $env:SVF_HEALTH_SOURCE='synthetic' before the Python command.)

The existing frozen development workbook is copied unchanged. Its three data sheets
are also exported as frozen_*.csv. The loader checks canonical sheet contents against
five_year_history.sha256, not the binary XLSX file hash. manifest.json has binary hashes.
Do not edit the frozen workbook or confuse this 80-engine study with the 20-engine app.
The spent sealed holdout is deliberately excluded; do not regenerate or rescore it.

Tests also build focused edge cases in Python; this is not every test's universal input.
Source definitions: svf/fleet.py, health.py, history.py, forecast.py and fiveyear.py.
Read data_dictionary.csv for columns. USD M means millions of US dollars. Date ranges
are scenario ranges, not calibrated confidence intervals. Sensor units are arbitrary.

## Inventory

""" + inventory + "\n", encoding="utf-8")
    shutil.copy2(ROOT / "LICENSE", out / "LICENSE")
    files = {p.name: {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size}
             for p in sorted(out.iterdir()) if p.is_file() and p.name != "manifest.json"}
    (out / "manifest.json").write_text(json.dumps({"all_synthetic": True, "files": files}, indent=2))
    target = ROOT / "docs" / "demo-data.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file():
                z.write(p, "demo-data/" + p.name)
    print(json.dumps({"archive": str(target), "rows": {k: len(v) for k, v in frames.items()}}, indent=2))


if __name__ == "__main__":
    export()
