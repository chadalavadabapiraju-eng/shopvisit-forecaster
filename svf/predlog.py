"""Append-only log of predictions and what actually happened.

Two tables in SQLite (standard library):

* ``predictions``: written once when a plan is made; never updated or deleted.
* ``outcomes``: written later, one row per prediction, with correct/deviation.

Kinds of prediction:
  ``shop_visit_date``  predicted date with an early-late window; correct if the actual
                       induction falls inside the window; error in days from the date.
  ``structure_finding`` probability that a flagged position has a finding at induction;
                       correct if (p >= 0.5) matches what was found; scored by Brier.

``simulate_outcomes`` fabricates outcomes from the predictions plus random noise so the
demo has something to report. Those rows are tagged ``source='simulated'`` and are shown
separately: they demonstrate the mechanism and say nothing about real accuracy.
"""
from __future__ import annotations

import hashlib
import os
import sqlite3
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  made_on TEXT NOT NULL, plan_date TEXT NOT NULL, model_version TEXT NOT NULL,
  kind TEXT NOT NULL, subject TEXT NOT NULL, predicted TEXT NOT NULL,
  predicted_date TEXT, window_start TEXT, window_end TEXT,
  probability REAL, prob_lo REAL, prob_hi REAL, inputs_hash TEXT,
  UNIQUE (kind, subject, plan_date, model_version, predicted)
);
CREATE TABLE IF NOT EXISTS outcomes (
  prediction_id INTEGER PRIMARY KEY REFERENCES predictions(id),
  recorded_on TEXT NOT NULL, source TEXT NOT NULL CHECK (source IN ('recorded','simulated')),
  observed TEXT NOT NULL, observed_date TEXT, observed_flag INTEGER,
  correct INTEGER NOT NULL, error_days REAL, brier REAL
);
CREATE TRIGGER IF NOT EXISTS predictions_no_update BEFORE UPDATE ON predictions
BEGIN SELECT RAISE(ABORT, 'predictions are append-only'); END;
CREATE TRIGGER IF NOT EXISTS predictions_no_delete BEFORE DELETE ON predictions
BEGIN SELECT RAISE(ABORT, 'predictions are append-only'); END;
"""


def default_path() -> str:
    return os.environ.get("SVF_PREDICTION_LOG", str(Path("var") / "prediction_log.sqlite"))


def inputs_hash(payload: str) -> str:
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


class PredictionLog:
    def __init__(self, path: str | None = None):
        path = path or default_path()
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.executescript(SCHEMA)

    def close(self):
        self.db.close()

    # ---- writing predictions ----
    def log_plan(self, forecast: pd.DataFrame, plan_date: date, model_version: str, scenario_id: str,
                 structure: pd.DataFrame | None = None) -> int:
        """Log each engine's next-visit date window and each flagged-position finding
        probability. Returns the number of NEW rows (re-logging a plan adds nothing)."""
        before = self.db.total_changes
        made, h = date.today().isoformat(), inputs_hash(scenario_id)
        for r in forecast.itertuples():
            self.db.execute(
                "INSERT OR IGNORE INTO predictions (made_on, plan_date, model_version, kind, subject, predicted,"
                " predicted_date, window_start, window_end, inputs_hash) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (made, str(plan_date), model_version, "shop_visit_date", r.esn, str(r.sv_date), str(r.sv_date),
                 str(r.sv_date_early), str(r.sv_date_late), h))
        if structure is not None:
            for r in structure.itertuples():
                self.db.execute(
                    "INSERT OR IGNORE INTO predictions (made_on, plan_date, model_version, kind, subject, predicted,"
                    " probability, prob_lo, prob_hi, inputs_hash) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (made, str(plan_date), model_version, "structure_finding", f"{r.esn}|{r.position_id}",
                     "finding", r.p_finding, r.p_lo80, r.p_hi80, h))
        self.db.commit()
        return self.db.total_changes - before

    # ---- writing outcomes ----
    def record_visit_outcome(self, prediction_id: int, observed_date: date, source: str = "recorded"):
        p = self.db.execute("SELECT predicted_date, window_start, window_end, kind FROM predictions WHERE id=?",
                            (prediction_id,)).fetchone()
        if p is None or p[3] != "shop_visit_date":
            raise ValueError("Not a shop-visit-date prediction")
        pred, lo, hi = (date.fromisoformat(x) for x in p[:3])
        err = (observed_date - pred).days
        self._put(prediction_id, source, str(observed_date), str(observed_date), None,
                  int(lo <= observed_date <= hi), float(err), None)

    def record_finding_outcome(self, prediction_id: int, found: bool, source: str = "recorded"):
        p = self.db.execute("SELECT probability, kind FROM predictions WHERE id=?", (prediction_id,)).fetchone()
        if p is None or p[1] != "structure_finding":
            raise ValueError("Not a structure-finding prediction")
        prob = p[0]
        self._put(prediction_id, source, "finding" if found else "no finding", None, int(found),
                  int((prob >= 0.5) == bool(found)), None, float((prob - int(found)) ** 2))

    def _put(self, pid, source, observed, odate, flag, correct, err, brier):
        self.db.execute("INSERT OR REPLACE INTO outcomes VALUES (?,?,?,?,?,?,?,?,?)",
                        (pid, date.today().isoformat(), source, observed, odate, flag, correct, err, brier))
        self.db.commit()

    def simulate_outcomes(self, seed: int = 0, date_sd_days: float = 45.0, early_bias_days: float = -15.0,
                          truth_dates: dict | None = None) -> int:
        """FABRICATE outcomes for unresolved predictions (demo only; source='simulated').

        Dates: ``truth_dates[subject]`` when given (so several model versions are scored
        against the same "reality"), else predicted + Normal(early_bias, sd). Findings:
        Bernoulli at the predicted probability perturbed by +/-0.1. Returns outcomes written.
        """
        rng = np.random.default_rng(seed)
        rows = self.db.execute("SELECT id, kind, predicted_date, probability FROM predictions "
                               "WHERE id NOT IN (SELECT prediction_id FROM outcomes) ORDER BY id").fetchall()
        for pid, kind, pdate, prob in rows:
            if kind == "shop_visit_date":
                subject = self.db.execute("SELECT subject FROM predictions WHERE id=?", (pid,)).fetchone()[0]
                if truth_dates and subject in truth_dates:
                    d = truth_dates[subject]
                else:
                    d = (pd.Timestamp(date.fromisoformat(pdate)) +
                         pd.Timedelta(days=int(round(rng.normal(early_bias_days, date_sd_days))))).date()
                self.record_visit_outcome(pid, d, "simulated")
            else:
                q = float(np.clip(prob + rng.uniform(-0.1, 0.1), 0, 1))
                self.record_finding_outcome(pid, bool(rng.random() < q), "simulated")
        return len(rows)

    # ---- reading ----
    def table(self) -> pd.DataFrame:
        return pd.read_sql_query(
            "SELECT p.id, p.plan_date, p.model_version, p.kind, p.subject, p.predicted, p.window_start, p.window_end,"
            " p.probability, o.source, o.observed, o.correct, o.error_days, o.brier"
            " FROM predictions p LEFT JOIN outcomes o ON o.prediction_id = p.id ORDER BY p.id", self.db)

    def summary(self) -> pd.DataFrame:
        """Per kind, model version and outcome source: predictions, resolved, hit rate, MAE days, mean Brier."""
        t = self.table()
        if t.empty:
            return pd.DataFrame(columns=["kind", "model_version", "source", "predictions", "resolved", "hit_rate", "mae_days", "mean_brier"])
        rows = []
        for (kind, ver), g in t.groupby(["kind", "model_version"]):
            rows.append({"kind": kind, "model_version": ver, "source": "pending", "predictions": int(g["source"].isna().sum()),
                         "resolved": 0, "hit_rate": None, "mae_days": None, "mean_brier": None})
            for src, s in g.dropna(subset=["source"]).groupby("source"):
                rows.append({"kind": kind, "model_version": ver, "source": src, "predictions": len(s), "resolved": len(s),
                             "hit_rate": round(float(s["correct"].mean()), 3),
                             "mae_days": None if s["error_days"].isna().all() else round(float(s["error_days"].abs().mean()), 1),
                             "mean_brier": None if s["brier"].isna().all() else round(float(s["brier"].mean()), 3)})
        return pd.DataFrame(rows)

    def calibration(self, bins=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0001)) -> pd.DataFrame:
        """Predicted probability bucket vs how often a finding really occurred."""
        t = self.table()
        t = t[(t["kind"] == "structure_finding") & t["source"].notna()].copy()
        if t.empty:
            return pd.DataFrame(columns=["bucket", "n", "mean_predicted", "observed_rate"])
        t["found"] = (t["observed"] == "finding").astype(int)
        t["bucket"] = pd.cut(t["probability"], list(bins), right=False)
        g = t.groupby("bucket", observed=True).agg(n=("found", "size"), mean_predicted=("probability", "mean"),
                                                   observed_rate=("found", "mean")).reset_index()
        g["bucket"] = g["bucket"].astype(str)
        return g.round(3)

    def deviations(self, top: int = 10) -> pd.DataFrame:
        """Largest misses: visit dates outside the window, and confident findings that did not occur."""
        t = self.table()
        t = t[t["source"].notna()]
        v = t[(t["kind"] == "shop_visit_date") & (t["correct"] == 0)].assign(miss=lambda d: d["error_days"].abs())
        f = t[(t["kind"] == "structure_finding") & (t["correct"] == 0)].assign(miss=lambda d: d["brier"])
        return pd.concat([v, f]).sort_values("miss", ascending=False).head(top)[
            ["id", "kind", "subject", "predicted", "window_start", "window_end", "probability", "observed",
             "error_days", "source"]]
