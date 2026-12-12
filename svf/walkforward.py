"""Walk-forward test on the frozen five-year history.

At the start of Year 3, Year 4 and Year 5 (the "checkpoints") every engine gets a
predicted next-removal date using ONLY data recorded before that checkpoint. When the
year has passed, predictions are scored against what actually happened, deviations are
used to correct the next checkpoint's model, and the cycle repeats. Nothing is ever
rewritten: each checkpoint's predictions are new rows, and earlier ones stay as made.

Three versions are produced at every checkpoint:

* ``layer1``        deterministic: removal when cycles since the last visit reach the mean past
                    interval (a plain historical average, recomputed each year).
* ``layer2_static`` learned once: wear accrues at ``stress ** -b`` per cycle; the allowed wear
                    and ``b`` are fitted at the Year 3 checkpoint and never updated again.
* ``layer2``        learned every year: the same model refitted on all data recorded so far,
                    i.e. the correction carried into the next year, with prediction windows
                    widened to the error spread observed in earlier years.
* ``survival``      Weibull survival model (``svf/survival.py``) that also uses engines still
                    flying (right-censored); the date is its median remaining life and the
                    window its own 10-90% range; it also gives P(removal within 12 months).
* ``survival_cal``  the same dates with the window rescaled by cross-fitted calibration.
* ``layer2_cohort`` layer2 plus a nested categorical cohort adjustment (``svf/cohort.py``),
                    used only when a pre-declared cohort definition beats the base model
                    out-of-time on the last recorded year; otherwise identical to ``layer2``.

Comparing ``layer2`` with ``layer2_static`` shows whether yearly correction helps. A bias
shift from past deviations is deliberately NOT used: the deviations of removals that happened
in a year are biased by how they were selected (it flips sign depending on whether you select
on the actual or on the predicted date), so shifting dates by them made results worse.

Scoring is on removals that actually happened inside the year. ``recall`` is the share of
those that were predicted inside the year; ``false_alarms`` counts engines predicted
inside the year whose removal came later. Whether accuracy improves every year is
reported, not assumed: with ~20 removals a year the yearly figures are noisy.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import cohort, survival
from .fiveyear import N_YEARS, FIRST_YEAR, asof_view, year_start
from .predlog import PredictionLog

Z80 = 1.2816
VERSIONS = ("layer1", "layer2_static", "layer2", "layer2_cohort", "survival", "survival_cal")
FIRST_CHECKPOINT = 3  # predict from Year 3, using Years 1-2
OVERDUE_DAYS = 30     # an engine already past its expected life is predicted this soon


@dataclass(frozen=True)
class Fit:
    n_visits: int
    mean_interval: float   # layer 1
    sd_log_raw: float
    a: float               # layer 2: log allowed wear at stress 1.0
    b: float               # layer 2: log(interval) slope on log(stress)
    sd_log: float
    emp_sd_days: float     # observed error spread of earlier years (nan until errors exist)


def _fit(visits: pd.DataFrame, emp_sd: float) -> Fit:
    if len(visits) < 20:
        raise ValueError(f"Need at least 20 recorded visits to fit, have {len(visits)}")
    y, x = np.log(visits["interval_cycles"].to_numpy(float)), np.log(visits["avg_stress"].to_numpy(float))
    b, a = np.polyfit(x, y, 1)
    sd = float(np.sqrt(np.sum((y - (a + b * x)) ** 2) / (len(x) - 2)))
    return Fit(len(visits), float(visits["interval_cycles"].mean()), float(np.std(y, ddof=1)), float(a), float(b), sd, emp_sd)


def _segments(last: pd.Timestamp, t: pd.Timestamp, stress_by_year: dict[int, float], s_pre: float):
    """Yield (months, stress) pieces between the last visit and the checkpoint."""
    cur = last
    while cur < t:
        end = min(t, pd.Timestamp(year=cur.year + 1, month=1, day=1))
        s = s_pre if cur.year < FIRST_YEAR else stress_by_year[cur.year - FIRST_YEAR + 1]
        yield (end - cur).days / 30.4, s
        cur = end


def predict_checkpoint(data: dict[str, pd.DataFrame], year_index: int, emp_sd_days: float = float("nan"),
                       static_fit: Fit | None = None) -> tuple[pd.DataFrame, Fit]:
    """Predictions at the start of Year ``year_index`` from data recorded before it.

    ``static_fit`` is the model fitted at the first checkpoint; its parameters drive the
    ``layer2_static`` rows (current engine state, old parameters). Without it, the
    current fit is used for both.
    """
    t = year_start(year_index)
    view = asof_view(data, year_index)  # the ONLY data a prediction may read
    visits, ey, engines = view["Visits"], view["EngineYears"], view["Engines"]
    fit = _fit(visits, emp_sd_days)
    sf = static_fit or fit
    choice = cohort.choose(visits, engines, t)
    last_ws = visits.sort_values("visit_date").groupby("esn")["workscope"].last()
    vals = {e.esn: {"customer": e.customer, "util_band": cohort.util_band(e.cycles_per_month),
                    "prev_workscope": last_ws.get(e.esn, "unknown")} for e in engines.itertuples()}
    adj = cohort.engine_adjustments(choice, visits, engines, fit.a, fit.b, vals)
    rows = []
    for e in engines.itertuples():
        past = visits[visits["esn"] == e.esn]["visit_date"]
        last = past.max() if len(past) else pd.Timestamp(e.prev_visit_date)
        sy = dict(zip(ey[ey["esn"] == e.esn]["year"], ey[ey["esn"] == e.esn]["avg_stress"]))
        cpm = float(e.cycles_per_month)
        cslsv = cpm * (t - last).days / 30.4
        s_now = sy[year_index - 1]
        a_log, level, n_c = adj[e.esn]
        row = {"esn": e.esn, "plan_date": t, "last_visit": last, "cslsv": round(cslsv), "stress_now": s_now,
               "cohort_name": choice.name or "none", "cohort_level": level, "cohort_n": n_c,
               "cohort_adj": round(a_log, 4)}

        def at(c):
            return t + pd.Timedelta(days=max(0.0, c) / cpm * 30.4)

        floor = OVERDUE_DAYS / 30.4 * cpm  # cycles worth of the overdue floor
        # layer 1: mean interval in cycles
        l1_left = fit.mean_interval - cslsv
        s1 = np.exp(Z80 * fit.sd_log_raw)
        d1 = at(max(l1_left, floor))
        out = {"layer1": (d1, min(at(fit.mean_interval / s1 - cslsv), d1), max(at(fit.mean_interval * s1 - cslsv), d1),
                          l1_left <= 0)}
        # layer 2: wear budget exp(a) at stress 1.0 and slope b; static uses the old parameters
        for ver, f in (("layer2_static", sf), ("layer2", fit), ("layer2_cohort", fit)):
            wear = sum(m * cpm * s ** -f.b for m, s in _segments(last, t, sy, float(e.stress_pre)))
            rate, spread = s_now ** -f.b, np.exp(Z80 * f.sd_log)
            budget = np.exp(f.a + (a_log if ver == "layer2_cohort" else 0.0))
            left = (budget - wear) / rate
            d, lo, hi = at(max(left, floor)), at((budget / spread - wear) / rate), at((budget * spread - wear) / rate)
            if ver in ("layer2", "layer2_cohort") and np.isfinite(fit.emp_sd_days):  # widen to the observed error spread
                half = max((hi - lo).days / 2, Z80 * fit.emp_sd_days)
                lo, hi = d - pd.Timedelta(days=half), d + pd.Timedelta(days=half)
            out[ver] = (d, min(lo, d), max(hi, d), left <= 0)  # an overdue engine's window must still hold its date
        for ver, (d, lo, hi, over) in out.items():
            rows.append({**row, "version": ver, "predicted": d.normalize(), "window_early": max(lo, t).normalize(),
                         "window_late": hi.normalize(), "overdue": bool(over)})
    try:
        sv, _, _ = survival.predict(view, year_index)
    except ValueError:  # too few finished intervals to fit: no survival rows
        sv = pd.DataFrame()
    base = {r["esn"]: {k: r[k] for k in ("esn", "plan_date", "last_visit", "cslsv", "stress_now")}
            for r in rows if r["version"] == "layer2"}
    for r in sv.itertuples():
        for ver, lo, hi in (("survival", r.window_early, r.window_late), ("survival_cal", r.cal_early, r.cal_late)):
            rows.append({**base[r.esn], "version": ver, "predicted": r.predicted, "window_early": max(lo, t),
                         "window_late": max(hi, r.predicted), "overdue": False, "p_remove_12m": r.p_remove_12m})
    return pd.DataFrame(rows), fit


def score(preds: pd.DataFrame, visits: pd.DataFrame, year_index: int) -> pd.DataFrame:
    """Join predictions to the first real removal on/after the checkpoint.

    ``actual`` is NaT when no removal happened by the end of Year 5. ``in_year`` is True
    when that removal fell inside the checkpoint's own year; deviation_days = actual - predicted.
    """
    t = year_start(year_index)
    nxt = visits[visits["visit_date"] >= t].groupby("esn")["visit_date"].min().rename("actual")
    out = preds.merge(nxt, left_on="esn", right_index=True, how="left")
    out["in_year"] = out["actual"].notna() & (out["actual"] < year_start(year_index + 1)) if year_index < N_YEARS + 1 else False
    out["deviation_days"] = (out["actual"] - out["predicted"]).dt.days
    out["hit_window"] = (out["actual"] >= out["window_early"]) & (out["actual"] <= out["window_late"])
    return out


def summarise(scored: pd.DataFrame, year_index: int) -> pd.DataFrame:
    t_end = year_start(year_index + 1)
    rows = []
    for ver, g in scored.groupby("version", sort=False):
        happened = g[g["in_year"]]
        pred_in = g[g["predicted"] < t_end]
        resolvable = pred_in[(pred_in["actual"].notna()) | (year_index < N_YEARS)]  # Year 5: later fate unknown
        false_alarms = int((~resolvable["in_year"]).sum())
        rows.append({
            "year": year_index, "version": ver, "removals_in_year": len(happened),
            "mae_days": round(float(happened["deviation_days"].abs().mean()), 1) if len(happened) else np.nan,
            "median_abs_days": round(float(happened["deviation_days"].abs().median()), 1) if len(happened) else np.nan,
            "bias_days": round(float(happened["deviation_days"].mean()), 1) if len(happened) else np.nan,
            "window_hit_rate": round(float(happened["hit_window"].mean()), 3) if len(happened) else np.nan,
            "recall": round(float((happened["predicted"] < t_end).mean()), 3) if len(happened) else np.nan,
            "false_alarms": false_alarms,
            "brier_12m": round(float(((g["p_remove_12m"].fillna((g["predicted"] < t_end).astype(float))
                                       - (g["actual"].notna() & (g["actual"] < t_end)).astype(float)) ** 2).mean()), 4)
            if "p_remove_12m" in g else
            round(float((((g["predicted"] < t_end).astype(float)) - (g["actual"].notna() & (g["actual"] < t_end)).astype(float)).pow(2).mean()), 4),
        })
    return pd.DataFrame(rows)


def spread_from(history: list[pd.DataFrame]) -> float:
    """Spread (sd, days) of layer-2 deviations already scored; nan with fewer than 5."""
    if not history:
        return float("nan")
    d = pd.concat(history)
    d = d[(d["version"] == "layer2") & d["in_year"]]["deviation_days"].to_numpy(float)
    return float(d.std(ddof=1)) if len(d) >= 5 else float("nan")


def run(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Run Years 3..5 in order. Returns predictions, scored, summary and models tables."""
    all_preds, all_scored, summaries, models = [], [], [], []
    history: list[pd.DataFrame] = []
    static_fit = None
    for y in range(FIRST_CHECKPOINT, N_YEARS + 1):
        preds, fit = predict_checkpoint(data, y, spread_from(history), static_fit)
        static_fit = static_fit or fit
        scored = score(preds, data["Visits"], y)
        history.append(scored)
        all_preds.append(preds)
        all_scored.append(scored)
        summaries.append(summarise(scored, y))
        ch = cohort.choose(asof_view(data, y)["Visits"], data["Engines"], year_start(y))
        models.append({"year": y, "data_through": year_start(y) - pd.Timedelta(days=1), **fit.__dict__,
                       "cohort_choice": ch.name or "none", "cohort_reason": ch.reason})
    return {"predictions": pd.concat(all_preds, ignore_index=True), "scored": pd.concat(all_scored, ignore_index=True),
            "summary": pd.concat(summaries, ignore_index=True), "models": pd.DataFrame(models)}


def to_prediction_log(res: dict[str, pd.DataFrame], log: PredictionLog) -> dict:
    """Store every prediction once (frozen) and the scored outcomes.

    If a prediction already exists for the same checkpoint, version and engine, the stored date
    must equal the recomputed one: a mismatch means data or code changed under a frozen
    prediction, and raises instead of overwriting.
    """
    added = 0
    sql = ("SELECT id, predicted_date FROM predictions WHERE kind='shop_visit_date' AND subject=? "
           "AND plan_date=? AND model_version=?")
    # 1) check every stored prediction against the recomputed one BEFORE writing anything
    for r in res["scored"].itertuples():
        for _id, stored in log.db.execute(sql, (r.esn, str(r.plan_date.date()), f"wf-{r.version}")).fetchall():
            if stored != str(r.predicted.date()):
                raise RuntimeError(f"Frozen prediction changed for {r.esn} {r.version} {r.plan_date.year}: "
                                   f"{stored} -> {r.predicted.date()}")
    # 2) add the new ones (existing ones are ignored) and record outcomes once
    for (y, ver), g in res["scored"].groupby([res["scored"]["plan_date"].dt.year, "version"]):
        fc = pd.DataFrame({"esn": g["esn"], "sv_date": g["predicted"].dt.date,
                           "sv_date_early": g["window_early"].dt.date, "sv_date_late": g["window_late"].dt.date})
        added += log.log_plan(fc, g["plan_date"].iloc[0].date(), f"wf-{ver}", "frozen-five-year")
        for r in g.itertuples():
            pid = log.db.execute(sql, (r.esn, str(r.plan_date.date()), f"wf-{ver}")).fetchone()[0]
            if r.in_year and log.db.execute("SELECT 1 FROM outcomes WHERE prediction_id=?", (pid,)).fetchone() is None:
                log.record_visit_outcome(pid, r.actual.date(), "recorded")
    return {"new_predictions": added}


def write_results(res: dict[str, pd.DataFrame], path: Path, data_hash: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    s = res["summary"]
    best = s.pivot(index="year", columns="version", values="mae_days")
    notes = pd.DataFrame({"note": [
        "Synthetic data. Predictions use only data recorded before each checkpoint (Year 3, 4, 5 start).",
        "Frozen inputs: data/five_year_history.xlsx, SHA-256 " + data_hash,
        "Predictions are never edited. A later checkpoint adds new rows with its own plan_date.",
        "Scoring set: removals that happened inside the checkpoint's year (about 20-30 per year); figures are noisy.",
        "MAE by year (days) per version:\n" + best.to_string(),
        "layer2_static = Year-3 model never updated; layer2 = refitted every year. Their gap is the effect of yearly correction.",
        "Bias is not shifted from past deviations: it depends on how removals are selected and made results worse.",
        "The generator's wear-stress link is authored, so a learned model beating layer1 is expected here; with real data that is the thing to check.",
    ]})
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        notes.to_excel(xw, sheet_name="README", index=False)
        s.to_excel(xw, sheet_name="Summary", index=False)
        res["models"].to_excel(xw, sheet_name="Models", index=False)
        sc = res["scored"].copy()
        for c in ("plan_date", "last_visit", "predicted", "window_early", "window_late", "actual"):
            sc[c] = pd.to_datetime(sc[c]).dt.date
        sc.to_excel(xw, sheet_name="PredictionsScored", index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = 18
