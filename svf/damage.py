"""Flag structural positions that find damage often, and predict the work that follows.

Inputs are induction log cards joined to the part master (see ``history``). The
method is deliberately simple and explainable, not a black box:

* finding rate per position = findings / inductions, with an 80% Wilson interval;
* a shrunk rate pulls small samples toward the fleet average (empirical Bayes);
* **High** = enough inductions AND the interval's lower bound is at or above the
  threshold; **Watch** = the shrunk rate reaches the threshold but evidence is thin;
* cycle sensitivity = rate in high-CSN inductions / rate in low-CSN inductions;
* P(operation) = P(finding) x P(disposition | finding), Laplace-smoothed.

Caveats: only inspected positions can show findings (selection bias), samples are
small, and a flag is a correlation, not a root cause. Synthetic data only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .history import PART_MASTER

Z80 = 1.2816  # two-sided 80% interval
DISPOSITIONS = ["Blend", "Repair", "Replace"]


def wilson(k: float, n: float, z: float = Z80) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def confidence_label(n: int, lo: float, hi: float) -> str:
    """Plain-language evidence strength from sample size and interval width."""
    width = hi - lo
    if n >= 40 and width <= 0.25:
        return "High"
    if n >= 20 and width <= 0.40:
        return "Medium"
    return "Low"


def position_stats(cards: pd.DataFrame, threshold: float = 0.25, min_inductions: int = 20,
                   prior_strength: float = 10.0) -> pd.DataFrame:
    """One row per position: counts, rates, intervals, cycle sensitivity and flag."""
    if cards.empty:
        raise ValueError("No log cards")
    fleet_rate = cards["finding"].mean()
    split = cards["csn_at_visit"].median()
    rows = []
    for pos, g in cards.groupby("position_id"):
        n, k = len(g), int(g["finding"].sum())
        lo, hi = wilson(k, n)
        shrunk = (k + prior_strength * fleet_rate) / (n + prior_strength)
        hi_g, lo_g = g[g["csn_at_visit"] >= split], g[g["csn_at_visit"] < split]
        r_hi = hi_g["finding"].mean() if len(hi_g) else np.nan
        r_lo = lo_g["finding"].mean() if len(lo_g) else np.nan
        ratio = r_hi / r_lo if r_lo and r_lo > 0 else np.nan
        if n >= min_inductions and lo >= threshold:
            flag = "High"
        elif shrunk >= threshold or k / n >= threshold:
            flag = "Watch"
        else:
            flag = "Normal"
        rows.append({"position_id": pos, "inductions": n, "findings": k, "rate": round(k / n, 3),
                     "rate_shrunk": round(shrunk, 3), "rate_lo80": round(lo, 3), "rate_hi80": round(hi, 3),
                     "rate_low_csn": round(r_lo, 3), "rate_high_csn": round(r_hi, 3),
                     "cycle_ratio": None if np.isnan(ratio) else round(ratio, 2),
                     "flag": flag, "confidence": confidence_label(n, lo, hi)})
    out = pd.DataFrame(rows).merge(PART_MASTER, on="position_id", how="left")
    return out.sort_values(["rate_shrunk"], ascending=False).reset_index(drop=True)


def disposition_mix(cards: pd.DataFrame, position_id: str) -> dict:
    """P(Blend / Repair / Replace | finding) with Laplace smoothing, plus mean hours."""
    f = cards[(cards["position_id"] == position_id) & (cards["finding"] == 1)]
    counts = {d: int((f["disposition"] == d).sum()) for d in DISPOSITIONS}
    total = sum(counts.values()) + len(DISPOSITIONS)
    probs = {d: (counts[d] + 1) / total for d in DISPOSITIONS}
    hours = {d: float(f.loc[f["disposition"] == d, "labour_hours"].mean()) if counts[d] else np.nan for d in DISPOSITIONS}
    return {"n_findings": len(f), "probs": probs, "hours": hours}


def recommend(p_find: float, p_heavy: float, cycle_ratio: float | None, flag: str) -> str:
    if flag == "Normal":
        return "Routine inspection."
    out = []
    if p_heavy >= 0.4:
        out.append("Stage repair kit / replacement part and reserve a repair slot before induction")
    else:
        out.append("Plan targeted inspection and blend tooling; no part stock needed")
    if cycle_ratio is not None and cycle_ratio >= 1.5:
        out.append("rate climbs with cycles: add an earlier interim inspection")
    if p_find >= 0.5:
        out.append("expect a finding more often than not: include the hours in the workscope quote")
    return "; ".join(out) + "."


def predict_next_inductions(cards: pd.DataFrame, stats: pd.DataFrame, forecast: pd.DataFrame,
                            engines: list, flags: tuple[str, ...] = ("High", "Watch")) -> pd.DataFrame:
    """Per upcoming visit x flagged position: P(finding), P(repair/replace), expected hours.

    The finding probability uses the position's low- or high-CSN rate depending on the
    engine's cycles since new at the forecast visit, with the shrunk rate as fallback.
    """
    split = cards["csn_at_visit"].median()
    csn_by_esn = {e.esn: e.csn for e in engines}
    rows = []
    for st in stats[stats["flag"].isin(flags)].itertuples():
        mix = disposition_mix(cards, st.position_id)
        p_heavy = mix["probs"]["Repair"] + mix["probs"]["Replace"]
        exp_h = sum(mix["probs"][d] * (mix["hours"][d] if not np.isnan(mix["hours"][d]) else 0) for d in DISPOSITIONS)
        for f in forecast.itertuples():
            csn_sv = csn_by_esn[f.esn] + f.cycles_to_sv
            bucket = st.rate_high_csn if csn_sv >= split else st.rate_low_csn
            g = cards[(cards["position_id"] == st.position_id) &
                      ((cards["csn_at_visit"] >= split) == (csn_sv >= split))]
            lo, hi = wilson(int(g["finding"].sum()), len(g))
            p = float(np.nan_to_num(bucket, nan=st.rate_shrunk))
            rows.append({"esn": f.esn, "sv_date": f.sv_date, "position_id": st.position_id,
                         "description": st.description, "flag": st.flag,
                         "p_finding": round(p, 3), "p_lo80": round(lo, 3), "p_hi80": round(hi, 3),
                         "p_repair_or_replace": round(p * p_heavy, 3),
                         "expected_extra_hours": round(p * exp_h, 1),
                         "confidence": confidence_label(len(g), lo, hi),
                         "recommendation": recommend(p, p_heavy, st.cycle_ratio, st.flag)})
    cols = ["esn", "sv_date", "position_id", "description", "flag", "p_finding", "p_lo80", "p_hi80",
            "p_repair_or_replace", "expected_extra_hours", "confidence", "recommendation"]
    return pd.DataFrame(rows, columns=cols).sort_values(["sv_date", "p_finding"], ascending=[True, False]).reset_index(drop=True)


def backtest(cards: pd.DataFrame, holdout_years: int = 3, **kw) -> dict:
    """Learn on older inductions, score on the most recent ``holdout_years``.

    Returns Brier score of the per-position rate vs the fleet-average baseline
    (lower is better; skill > 0 means the position model beats the baseline), plus
    precision and recall of the High/Watch flags against test-period rates >= threshold.
    """
    d = pd.to_datetime(cards["visit_date"])
    cut = d.max() - pd.DateOffset(years=holdout_years)
    train, test = cards[d <= cut], cards[d > cut]
    if len(train) < 100 or len(test) < 50:
        raise ValueError("Not enough history to backtest")
    threshold = kw.get("threshold", 0.25)
    st = position_stats(train, **kw)
    rate = st.set_index("position_id")["rate_shrunk"]
    base = train["finding"].mean()
    y = test["finding"].to_numpy()
    p_pos = test["position_id"].map(rate).to_numpy()
    brier_pos, brier_base = float(np.mean((p_pos - y) ** 2)), float(np.mean((base - y) ** 2))
    test_rate = test.groupby("position_id")["finding"].mean()
    actual_pos = set(test_rate[test_rate >= threshold].index)
    flagged = set(st.loc[st["flag"].isin(["High", "Watch"]), "position_id"])
    tp = len(flagged & actual_pos)
    return {"train_inductions": int(train.groupby(["esn", "visit_date"]).ngroups),
            "test_inductions": int(test.groupby(["esn", "visit_date"]).ngroups),
            "brier_position_model": round(brier_pos, 4), "brier_fleet_average": round(brier_base, 4),
            "skill_vs_fleet_average": round(1 - brier_pos / brier_base, 3),
            "flag_precision": round(tp / len(flagged), 2) if flagged else None,
            "flag_recall": round(tp / len(actual_pos), 2) if actual_pos else None,
            "flagged": sorted(flagged), "high_in_test": sorted(actual_pos)}
