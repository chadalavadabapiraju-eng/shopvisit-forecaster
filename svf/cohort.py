"""Nested categorical cohorts that may adjust the learned model, if (and only if) they earn it.

Candidate columns are fixed in advance (``COHORTS``); nothing is searched freely. For a
checkpoint the procedure sees only data recorded before it:

1. Fit the base stress model on visits older than one year before the checkpoint.
2. For each candidate cohort definition, compute the shrunken mean residual per cohort from
   that older data and apply it to the most recent year of visits (out-of-time).
3. Keep a definition only if it lowers the mean absolute log error by at least
   ``MIN_GAIN`` and both sides have enough cases; pick the best. Otherwise no cohort is
   used and the result equals the base model.
4. Adjustments use a cohort only when it holds at least ``MIN_COHORT`` cases (two-column
   cohorts fall back to their first column, then to the fleet), and are shrunk towards zero
   by ``SHRINK_K`` pseudo-cases. The level used is always reported.

With ~25 removals a year this is a deliberately conservative test: most of the time the
right answer is "no cohort helps", and that is what it returns on data without a cohort effect.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

COHORTS: dict[str, list[str]] = {
    "customer": ["customer"],
    "util_band": ["util_band"],
    "prev_workscope": ["prev_workscope"],
    "customer_x_util": ["customer", "util_band"],
}
MIN_COHORT = 15
MIN_TRAIN = 20
MIN_TEST = 15
MIN_GAIN = 0.05
SHRINK_K = 10.0


def util_band(cycles_per_month: float) -> str:
    return "low" if cycles_per_month < 170 else ("mid" if cycles_per_month < 200 else "high")


def interval_table(visits: pd.DataFrame, engines: pd.DataFrame) -> pd.DataFrame:
    """One row per recorded visit with the cohort columns of the interval that ENDED there.

    ``prev_workscope`` is the workscope of the visit that started the interval, or
    "unknown" when that visit happened before the recorded window.
    """
    v = visits.sort_values(["esn", "visit_date"]).copy()
    v["prev_workscope"] = v.groupby("esn")["workscope"].shift(1).fillna("unknown")
    e = engines[["esn", "customer", "cycles_per_month"]].copy()
    e["util_band"] = e["cycles_per_month"].map(util_band)
    out = v.merge(e[["esn", "customer", "util_band"]], on="esn", how="left", validate="many_to_one")
    if len(out) != len(v) or out["customer"].isna().any():
        raise ValueError("Visit rows were lost or duplicated when attaching engine attributes")
    out["log_interval"] = np.log(out["interval_cycles"].astype(float))
    out["log_stress"] = np.log(out["avg_stress"].astype(float))
    return out


def _residuals(tbl: pd.DataFrame, a: float, b: float) -> pd.Series:
    return tbl["log_interval"] - (a + b * tbl["log_stress"])


def _fit_ab(tbl: pd.DataFrame) -> tuple[float, float]:
    b, a = np.polyfit(tbl["log_stress"], tbl["log_interval"], 1)
    return float(a), float(b)


def adjustments(train: pd.DataFrame, resid: pd.Series, cols: list[str]) -> dict:
    """Shrunken mean residual per cohort key: {key: (adj, n)}; keys are tuples of the column values."""
    g = pd.DataFrame({**{c: train[c].to_numpy() for c in cols}, "r": resid.to_numpy()}).groupby(cols)["r"].agg(["mean", "size"])
    return {(k if isinstance(k, tuple) else (k,)): (float(r["size"] / (r["size"] + SHRINK_K) * r["mean"]), int(r["size"]))
            for k, r in g.iterrows()}


def lookup(tables: dict[str, dict], name: str, values: dict) -> tuple[float, str, int]:
    """Adjustment for one engine: (log adjustment, level used, cohort size). Falls back to coarser levels."""
    cols = COHORTS[name]
    for depth in range(len(cols), 0, -1):
        key_name = name if depth == len(cols) else "|".join(cols[:depth])
        tab = tables.get(key_name)
        if tab is None:
            continue
        hit = tab.get(tuple(values[c] for c in cols[:depth]))
        if hit and hit[1] >= MIN_COHORT:
            return hit[0], "|".join(cols[:depth]), hit[1]
    return 0.0, "fleet", 0


def tables_for(train: pd.DataFrame, resid: pd.Series, name: str) -> dict[str, dict]:
    cols = COHORTS[name]
    out = {name: adjustments(train, resid, cols)}
    for depth in range(1, len(cols)):
        out["|".join(cols[:depth])] = adjustments(train, resid, cols[:depth])
    return out


@dataclass(frozen=True)
class CohortChoice:
    name: str | None                    # chosen definition, or None (no cohort earns a place)
    gains: dict = field(default_factory=dict)  # relative reduction in mean abs log error per definition
    n_train: int = 0
    n_test: int = 0
    reason: str = ""


def choose(visits: pd.DataFrame, engines: pd.DataFrame, checkpoint: pd.Timestamp) -> CohortChoice:
    """Pick a cohort definition using only visits before ``checkpoint`` (out-of-time on the last year)."""
    tbl = interval_table(visits[visits["visit_date"] < checkpoint], engines)
    cut = checkpoint - pd.DateOffset(years=1)
    train, test = tbl[tbl["visit_date"] < cut], tbl[tbl["visit_date"] >= cut]
    if len(train) < MIN_TRAIN or len(test) < MIN_TEST:
        return CohortChoice(None, {}, len(train), len(test), "not enough history to test cohorts")
    a, b = _fit_ab(train)
    r_train, r_test = _residuals(train, a, b), _residuals(test, a, b)
    base = float(np.mean(np.abs(r_test)))
    gains = {}
    for name, cols in COHORTS.items():
        tabs = tables_for(train, r_train, name)
        adj = np.array([lookup(tabs, name, {c: row[c] for c in cols})[0] for _, row in test.iterrows()])
        gains[name] = round(1 - float(np.mean(np.abs(r_test.to_numpy() - adj))) / base, 4)
    best = max(gains, key=gains.get)
    if gains[best] >= MIN_GAIN:
        return CohortChoice(best, gains, len(train), len(test), f"{best} cut out-of-time error by {gains[best]:.1%}")
    return CohortChoice(None, gains, len(train), len(test), f"no cohort cut error by {MIN_GAIN:.0%}; best was {best} ({gains[best]:.1%})")


def engine_adjustments(choice: CohortChoice, visits: pd.DataFrame, engines: pd.DataFrame, a: float, b: float,
                       engine_values: dict[str, dict]) -> dict[str, tuple[float, str, int]]:
    """Log-budget adjustment per engine from ALL visits before the checkpoint, for the chosen definition."""
    if choice.name is None:
        return {esn: (0.0, "fleet", 0) for esn in engine_values}
    tbl = interval_table(visits, engines)
    tabs = tables_for(tbl, _residuals(tbl, a, b), choice.name)
    return {esn: lookup(tabs, choice.name, vals) for esn, vals in engine_values.items()}
