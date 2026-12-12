"""Append-only log of predictions and what actually happened.

SQLite stores immutable predictions, scenario manifests and outcome revisions.

* ``predictions``: written once when a plan is made; never updated or deleted.
* ``outcomes``: written later, one row per prediction, with correct/deviation.
* ``outcome_history``: every outcome revision, retained when the current outcome changes.
* ``scenarios`` and ``simulated_events``: saved inputs and scenario-scoped demo events.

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
import json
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
  scenario_id TEXT NOT NULL, identity TEXT NOT NULL UNIQUE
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
CREATE TABLE IF NOT EXISTS scenarios (
  scenario_id TEXT PRIMARY KEY, manifest_json TEXT NOT NULL, truth_dates_json TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS scenarios_no_update BEFORE UPDATE ON scenarios
BEGIN SELECT RAISE(ABORT, 'scenario inputs are immutable'); END;
CREATE TRIGGER IF NOT EXISTS scenarios_no_delete BEFORE DELETE ON scenarios
BEGIN SELECT RAISE(ABORT, 'scenario inputs are immutable'); END;
CREATE TABLE IF NOT EXISTS outcome_history (
  revision_id INTEGER PRIMARY KEY AUTOINCREMENT,
  prediction_id INTEGER NOT NULL REFERENCES predictions(id),
  recorded_on TEXT NOT NULL, source TEXT NOT NULL CHECK (source IN ('recorded','simulated')),
  observed TEXT NOT NULL, observed_date TEXT, observed_flag INTEGER,
  correct INTEGER NOT NULL, error_days REAL, brier REAL
);
CREATE TRIGGER IF NOT EXISTS outcome_history_no_update BEFORE UPDATE ON outcome_history
BEGIN SELECT RAISE(ABORT, 'outcome history is append-only'); END;
CREATE TRIGGER IF NOT EXISTS outcome_history_no_delete BEFORE DELETE ON outcome_history
BEGIN SELECT RAISE(ABORT, 'outcome history is append-only'); END;
CREATE TABLE IF NOT EXISTS simulated_events (
  scenario_id TEXT NOT NULL, kind TEXT NOT NULL, subject TEXT NOT NULL, observed TEXT NOT NULL,
  PRIMARY KEY (scenario_id, kind, subject)
);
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
        self._migrate()
        self.db.executescript(SCHEMA)
        # Preserve the current outcome of legacy databases as their first known revision.
        self.db.execute("INSERT INTO outcome_history (prediction_id, recorded_on, source, observed, observed_date,"
                        " observed_flag, correct, error_days, brier) SELECT o.* FROM outcomes o WHERE NOT EXISTS "
                        "(SELECT 1 FROM outcome_history h WHERE h.prediction_id=o.prediction_id)")
        self.db.commit()
        self.db.execute("PRAGMA foreign_keys=ON")

    def _migrate(self):
        """Replace the legacy uniqueness constraint atomically, preserving IDs and outcomes."""
        columns = [r[1] for r in self.db.execute("PRAGMA table_info(predictions)")]
        if not columns or "identity" in columns:
            return
        definition = SCHEMA.split("CREATE TABLE IF NOT EXISTS outcomes")[0].replace(
            "CREATE TABLE IF NOT EXISTS predictions", "CREATE TABLE predictions_v2")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self.db.execute(definition)
            for row in self.db.execute("SELECT * FROM predictions").fetchall():
                legacy = dict(zip(columns, row))
                sid = "legacy:" + (legacy["inputs_hash"] or "unknown")
                identity = hashlib.sha256(json.dumps([sid, list(row)], default=str).encode()).hexdigest()
                self.db.execute("INSERT INTO predictions_v2 VALUES (" + ",".join("?" for _ in range(16)) + ")",
                                (*row, sid, identity))
            self.db.execute("DROP TABLE predictions")
            self.db.execute("ALTER TABLE predictions_v2 RENAME TO predictions")
            self.db.execute("PRAGMA user_version=2")

    def close(self):
        self.db.close()

    # ---- writing predictions ----
    def log_plan(self, forecast: pd.DataFrame, plan_date: date, model_version: str, scenario_id: str,
                 structure: pd.DataFrame | None = None, *, manifest: dict | None = None,
                 truth_dates: dict | None = None) -> int:
        with self.db:
            return self._log_plan(forecast, plan_date, model_version, scenario_id, structure,
                                  manifest=manifest, truth_dates=truth_dates)

    def _log_plan(self, forecast, plan_date, model_version, scenario_id, structure, *, manifest, truth_dates):
        """Log each engine's next-visit date window and each flagged-position finding
        probability. Returns the number of NEW rows (re-logging a plan adds nothing)."""
        before = self.db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        manifest_json = json.dumps(manifest or {"scenario_id": scenario_id}, sort_keys=True, default=str)
        truth_json = json.dumps({k: str(v) for k, v in (truth_dates or {}).items()}, sort_keys=True)
        existing = self.db.execute("SELECT manifest_json, truth_dates_json FROM scenarios WHERE scenario_id=?",
                                   (scenario_id,)).fetchone()
        if existing and existing != (manifest_json, truth_json):
            raise ValueError("Scenario ID already registered with different inputs or simulated truth")
        self.db.execute("INSERT OR IGNORE INTO scenarios VALUES (?,?,?)", (scenario_id, manifest_json, truth_json))
        made, h = date.today().isoformat(), inputs_hash(scenario_id)
        def insert(values):
            identity = hashlib.sha256(json.dumps([scenario_id, *values[1:]], default=str).encode()).hexdigest()
            self.db.execute("INSERT OR IGNORE INTO predictions (made_on, plan_date, model_version, kind, subject,"
                            " predicted, predicted_date, window_start, window_end, probability, prob_lo, prob_hi,"
                            " inputs_hash, scenario_id, identity) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (*values, h, scenario_id, identity))
        for r in forecast.itertuples():
            insert((made, str(plan_date), model_version, "shop_visit_date", r.esn, str(r.sv_date), str(r.sv_date),
                    str(r.sv_date_early), str(r.sv_date_late), None, None, None))
        if structure is not None:
            for r in structure.itertuples():
                insert((made, str(plan_date), model_version, "structure_finding", f"{r.esn}|{r.position_id}",
                        "finding", None, None, None, float(r.p_finding), float(r.p_lo80), float(r.p_hi80)))
        self.db.commit()
        return self.db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] - before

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
        values = (pid, pd.Timestamp.now(tz="UTC").isoformat(), source, observed, odate, flag, correct, err, brier)
        with self.db:
            self.db.execute("INSERT INTO outcome_history (prediction_id, recorded_on, source, observed, observed_date,"
                            " observed_flag, correct, error_days, brier) VALUES (?,?,?,?,?,?,?,?,?)", values)
            self.db.execute("INSERT INTO outcomes VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT(prediction_id) DO UPDATE SET "
                            "recorded_on=excluded.recorded_on, source=excluded.source, observed=excluded.observed,"
                            "observed_date=excluded.observed_date, observed_flag=excluded.observed_flag,"
                            "correct=excluded.correct,error_days=excluded.error_days,brier=excluded.brier", values)

    def simulate_outcomes(self, seed: int = 0, date_sd_days: float = 45.0, early_bias_days: float = -15.0,
                          truth_dates: dict | None = None, scenario_id: str | None = None) -> int:
        """FABRICATE outcomes for unresolved predictions (demo only; source='simulated').

        Prefer persisted scenario truth; an explicit override is allowed only for one
        scenario and must agree with any persisted truth. Otherwise fabricate from the
        first prediction. Reuse each scenario/subject event across model versions and calls.
        """
        rows = self.db.execute("SELECT id, kind, predicted_date, probability, subject, scenario_id FROM predictions "
                               "WHERE id NOT IN (SELECT prediction_id FROM outcomes) "
                               "AND (? IS NULL OR scenario_id=?) ORDER BY id", (scenario_id, scenario_id)).fetchall()
        if truth_dates is not None and len({r[5] for r in rows}) > 1:
            raise ValueError("Explicit simulated truth requires a single scenario")
        for pid, kind, pdate, prob, subject, sid in rows:
            rng = np.random.default_rng(int(hashlib.sha256(f"{seed}:{sid}:{kind}:{subject}".encode()).hexdigest()[:16], 16))
            saved = self.db.execute("SELECT observed FROM simulated_events WHERE scenario_id=? AND kind=? AND subject=?",
                                    (sid, kind, subject)).fetchone()
            record = self.db.execute("SELECT truth_dates_json FROM scenarios WHERE scenario_id=?", (sid,)).fetchone()
            scoped_truth = json.loads(record[0]) if record else {}
            if truth_dates is not None:
                supplied = {k: str(v) for k, v in truth_dates.items()}
                if scoped_truth and scoped_truth != supplied:
                    raise ValueError("Explicit truth differs from the persisted scenario")
                scoped_truth = supplied
            if kind == "shop_visit_date":
                if saved:
                    d = date.fromisoformat(saved[0])
                elif subject in scoped_truth:
                    d = date.fromisoformat(scoped_truth[subject])
                else:
                    d = (pd.Timestamp(date.fromisoformat(pdate)) +
                         pd.Timedelta(days=int(round(rng.normal(early_bias_days, date_sd_days))))).date()
                observed = str(d)
            else:
                q = float(np.clip(prob + rng.uniform(-0.1, 0.1), 0, 1))
                observed = saved[0] if saved else str(int(rng.random() < q))
            self.db.execute("INSERT OR IGNORE INTO simulated_events VALUES (?,?,?,?)", (sid, kind, subject, observed))
            self.db.commit()
            if kind == "shop_visit_date":
                self.record_visit_outcome(pid, d, "simulated")
            else:
                self.record_finding_outcome(pid, observed == "1", "simulated")
        return len(rows)

    # ---- reading ----
    def history(self) -> pd.DataFrame:
        """All outcome revisions, including superseded simulated or recorded observations."""
        return pd.read_sql_query("SELECT * FROM outcome_history ORDER BY revision_id", self.db)

    def scenarios(self) -> pd.DataFrame:
        return pd.read_sql_query("SELECT * FROM scenarios ORDER BY scenario_id", self.db)

    def table(self) -> pd.DataFrame:
        return pd.read_sql_query(
            "SELECT p.id, p.plan_date, p.model_version, p.kind, p.subject, p.predicted, p.window_start, p.window_end,"
            " p.probability, p.scenario_id, p.inputs_hash, o.source, o.observed, o.correct, o.error_days, o.brier"
            " FROM predictions p LEFT JOIN outcomes o ON o.prediction_id = p.id ORDER BY p.id", self.db)

    def summary(self) -> pd.DataFrame:
        """Per kind, model version and outcome source: predictions, resolved, hit rate, MAE days, mean Brier."""
        t = self.table()
        if t.empty:
            return pd.DataFrame(columns=["scenario_id", "kind", "model_version", "source", "predictions", "resolved", "hit_rate", "mae_days", "mean_brier"])
        rows = []
        for (sid, kind, ver), g in t.groupby(["scenario_id", "kind", "model_version"]):
            rows.append({"kind": kind, "model_version": ver, "source": "pending", "predictions": int(g["source"].isna().sum()),
                         "scenario_id": sid, "resolved": 0, "hit_rate": None, "mae_days": None, "mean_brier": None})
            for src, s in g.dropna(subset=["source"]).groupby("source"):
                rows.append({"kind": kind, "model_version": ver, "source": src, "predictions": len(s), "resolved": len(s),
                             "scenario_id": sid,
                             "hit_rate": round(float(s["correct"].mean()), 3),
                             "mae_days": None if s["error_days"].isna().all() else round(float(s["error_days"].abs().mean()), 1),
                             "mean_brier": None if s["brier"].isna().all() else round(float(s["brier"].mean()), 3)})
        return pd.DataFrame(rows)

    def calibration(self, bins=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0001)) -> pd.DataFrame:
        """Predicted probability bucket vs how often a finding really occurred."""
        t = self.table()
        t = t[(t["kind"] == "structure_finding") & t["source"].notna()].copy()
        if t.empty:
            return pd.DataFrame(columns=["scenario_id", "model_version", "source", "bucket", "n", "mean_predicted", "observed_rate"])
        t["found"] = (t["observed"] == "finding").astype(int)
        t["bucket"] = pd.cut(t["probability"], list(bins), right=False)
        g = t.groupby(["scenario_id", "model_version", "source", "bucket"], observed=True).agg(n=("found", "size"), mean_predicted=("probability", "mean"),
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
