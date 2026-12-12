"""As-of case files: one assembled, checked row per engine per checkpoint.

The coordinator is code, not a model. It joins the tables on declared keys with declared
cardinality, refuses silent row multiplication, uses only data recorded before the
checkpoint, lists the candidate dates from each layer side by side (never averaging them),
attaches flags, and writes a manifest (hashes of the data seen, the code and the case file)
so a predictor session's output can be tied to exactly what it was given.

Grains (one row per ...):
  engine date      (esn, checkpoint)
  structure risk   (esn, position_id, checkpoint)   declared and checked here; the frozen
                   five-year workbook has no part-master or log-card sheets, so the structure
                   case file is built from ``svf/history.py`` data elsewhere, not from it.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import fiveyear, walkforward
from .fiveyear import asof_view, year_start

GRAIN = {"engine_date": ["esn", "checkpoint"], "structure_risk": ["esn", "position_id", "checkpoint"]}
CODE_FILES = ("casefile.py", "cohort.py", "fiveyear.py", "survival.py", "walkforward.py")
_SHORT = {"layer1": "layer1", "layer2_static": "static", "layer2": "layer2", "layer2_cohort": "cohort"}


def check_grain(df: pd.DataFrame, keys: list[str], name: str = "table") -> None:
    """Raise unless ``keys`` are present, non-null and uniquely identify every row."""
    missing = [k for k in keys if k not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing key columns {missing}")
    if df[keys].isna().any().any():
        raise ValueError(f"{name}: null values in key columns {keys}")
    dup = df.duplicated(keys, keep=False)
    if dup.any():
        raise ValueError(f"{name}: {int(dup.sum())} rows share a key {keys}; grain is not {keys}")


def safe_merge(left: pd.DataFrame, right: pd.DataFrame, on: list[str], validate: str = "many_to_one") -> pd.DataFrame:
    """Left join that fails on key fan-out and on any change in the left row count."""
    out = left.merge(right, on=on, how="left", validate=validate)
    if len(out) != len(left):
        raise ValueError(f"merge on {on} changed the row count from {len(left)} to {len(out)}")
    return out


def assert_as_of(view: dict[str, pd.DataFrame], year_index: int) -> None:
    """Fail if any dated row at or after the checkpoint is present."""
    t = year_start(year_index)
    if (view["Visits"]["visit_date"] >= t).any() or (view["EngineYears"]["year"] >= year_index).any():
        raise ValueError("Data from the checkpoint onward is present in an as-of view")


def _canon(df: pd.DataFrame) -> bytes:
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_datetime64_any_dtype(d[c]):
            d[c] = d[c].dt.strftime("%Y-%m-%d")
    return d.to_csv(index=False, float_format="%.8g", lineterminator="\n").encode()


def build_case_files(view: dict[str, pd.DataFrame], year_index: int, emp_sd_days: float = float("nan"),
                     static_fit: walkforward.Fit | None = None) -> pd.DataFrame:
    """Wide case file: features, flags, provenance and each layer's candidate date and window."""
    assert_as_of(view, year_index)
    long, fit = walkforward.predict_checkpoint(view, year_index, emp_sd_days, static_fit)
    check_grain(long, ["esn", "version"], "predictions")
    t = year_start(year_index)
    feats = long[long["version"] == "layer2"].drop(columns=["version", "predicted", "window_early", "window_late"])
    feats = feats.drop(columns=[c for c in ("p_remove_12m",) if c in feats.columns])  # survival-only column
    wide = feats.copy()
    for ver, short in _SHORT.items():
        g = long[long["version"] == ver].set_index("esn")
        wide[f"{short}_date"] = wide["esn"].map(g["predicted"])
        wide[f"{short}_early"] = wide["esn"].map(g["window_early"])
        wide[f"{short}_late"] = wide["esn"].map(g["window_late"])
    eng = view["Engines"][["esn", "customer", "cycles_per_month"]]
    wide = safe_merge(wide, eng, ["esn"], "one_to_one")
    visits = view["Visits"]
    row_ids = visits.sort_values("visit_date").groupby("esn").tail(1)
    wide["last_visit_row"] = wide["esn"].map(pd.Series(row_ids.index.to_numpy(), index=row_ids["esn"].to_numpy())).fillna(-1).astype(int)
    lo, hi = float(visits["avg_stress"].min()), float(visits["avg_stress"].max())
    wide = wide.rename(columns={"overdue": "flag_overdue"})  # already past its expected life at the checkpoint
    wide["flag_stress_out_of_range"] = ~wide["stress_now"].between(lo, hi)
    wide["flag_no_visit_recorded"] = ~wide["esn"].isin(set(visits["esn"]))
    wide["flag_layers_disagree_days"] = (wide[["layer1_date", "layer2_date"]].max(axis=1)
                                         - wide[["layer1_date", "layer2_date"]].min(axis=1)).dt.days
    wide["sources"] = "Engines; Visits<checkpoint; EngineYears<year"
    wide = wide.rename(columns={"plan_date": "checkpoint"}).sort_values("esn").reset_index(drop=True)
    check_grain(wide, GRAIN["engine_date"], "case file")
    return wide


def code_hash(files=CODE_FILES) -> str:
    base = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for f in files:
        h.update(f.encode())
        h.update((base / f).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def manifest(view: dict[str, pd.DataFrame], case: pd.DataFrame, year_index: int) -> dict:
    """Hashes tying a predictor's output to the exact data, code and case file it was given."""
    return {"checkpoint": str(year_start(year_index).date()), "n_case_rows": len(case),
            "data_sha256": hashlib.sha256(b"".join(_canon(view[k]) for k in fiveyear.SHEETS)).hexdigest(),
            "case_file_sha256": hashlib.sha256(_canon(case)).hexdigest(), "code_sha256": code_hash()}


def sealed_outcomes(data: dict[str, pd.DataFrame], year_index: int) -> pd.DataFrame:
    """What really happened (first removal on/after the checkpoint). Held by the scorer only."""
    t = year_start(year_index)
    v = data["Visits"]
    return (v[v["visit_date"] >= t].groupby("esn")["visit_date"].min().rename("actual").reset_index())
