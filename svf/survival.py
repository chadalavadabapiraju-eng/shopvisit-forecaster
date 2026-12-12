"""Censoring-aware survival model for the next removal, with calibrated windows.

Why: the stress model in ``walkforward`` scores only removals that already happened, so engines
still flying (right-censored) are ignored. Here every engine contributes: finished intervals
are events, and each engine's current interval, which has lasted ``cslsv`` cycles so far, is a
censored observation. Everything is built from data recorded before the checkpoint.

Model: accelerated failure time, log(interval) = a + b*log(stress) + sigma*eps, fitted by
maximum likelihood with censored intervals included. A log-normal and a Weibull version are
implemented; the log-normal is the default (``FAMILY``) because it did better on development
seeds. For the Weibull (shape k = 1/sigma), an engine that has survived c0 cycles has remaining
life t_q - c0 with

    (t_q / lam)**k = (c0 / lam)**k - ln(1 - q),   lam = exp(a + b*log(stress))

and the log-normal analogue uses the normal survival function. In both cases so the date is the median remaining life, an overdue engine needs no arbitrary floor (its
remaining life shrinks as its hazard grows), and the same formula gives
P(removal within 12 months | survived so far).

Windows: the model's own 10-90% quantiles are tightened or widened by one factor ``c`` found
by cross-fitting: finished intervals are held out by engine, predicted from landmarks part-way
through their life, and ``c`` is the 80% quantile of how many model half-widths the true
remaining life fell from the median (split-conformal style). Caveat: only finished intervals
can be used, which leans toward shorter lives, so coverage is checked in simulation
(``scripts/multiseed_eval.py``) and not assumed.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from .fiveyear import FIRST_YEAR, asof_view, year_start

LANDMARKS = (0.2, 0.5, 0.8)
FOLDS = 5
MIN_EVENTS = 20


@dataclass(frozen=True)
class Weibull:
    a: float
    b: float
    sigma: float
    n_events: int
    n_censored: int

    @property
    def k(self) -> float:
        return 1.0 / self.sigma

    def lam(self, stress) -> np.ndarray:
        return np.exp(self.a + self.b * np.log(np.asarray(stress, float)))

    def remaining(self, c0, stress, q: float) -> np.ndarray:
        """Quantile ``q`` of remaining cycles given ``c0`` cycles already survived."""
        lam, k = self.lam(stress), self.k
        c0 = np.asarray(c0, float)
        return lam * ((c0 / lam) ** k - np.log1p(-q)) ** (1.0 / k) - c0

    def p_within(self, c0, stress, horizon_cycles) -> np.ndarray:
        """P(removed within ``horizon_cycles`` more cycles | survived ``c0``)."""
        lam, k = self.lam(stress), self.k
        c0 = np.asarray(c0, float)
        return 1.0 - np.exp(((c0 / lam) ** k) - (((c0 + np.asarray(horizon_cycles, float)) / lam) ** k))


def fit_weibull(time: np.ndarray, stress: np.ndarray, event: np.ndarray) -> Weibull:
    time, stress, event = (np.asarray(x, float) for x in (time, stress, event))
    if event.sum() < MIN_EVENTS:
        raise ValueError(f"Need at least {MIN_EVENTS} finished intervals, have {int(event.sum())}")
    lt, ls = np.log(time), np.log(stress)

    def nll(p):
        a, b, ln_sigma = p
        sigma = np.exp(ln_sigma)
        z = (lt - (a + b * ls)) / sigma
        ll = event * (-ln_sigma - lt + z) - np.exp(z)  # f = (1/(sigma t)) e^z exp(-e^z); S = exp(-e^z)
        return -ll.sum()

    b0, a0 = np.polyfit(ls[event == 1], lt[event == 1], 1)
    r = minimize(nll, [a0, b0, np.log(0.4)], method="BFGS")
    a, b, ln_sigma = r.x
    return Weibull(float(a), float(b), float(np.exp(ln_sigma)), int(event.sum()), int((event == 0).sum()))


@dataclass(frozen=True)
class LogNormal:
    """Log-normal AFT: log(interval) = a + b*log(stress) + sigma*N(0,1). Same interface as ``Weibull``."""
    a: float
    b: float
    sigma: float
    n_events: int
    n_censored: int

    def mu(self, stress) -> np.ndarray:
        return self.a + self.b * np.log(np.asarray(stress, float))

    def remaining(self, c0, stress, q: float) -> np.ndarray:
        c0 = np.asarray(c0, float)
        mu = self.mu(stress)
        sf0 = norm.sf((np.log(c0) - mu) / self.sigma)           # P(T > c0)
        z = norm.isf(sf0 * (1.0 - q))                           # survive to t_q with prob sf0*(1-q)
        return np.exp(mu + self.sigma * z) - c0

    def p_within(self, c0, stress, horizon_cycles) -> np.ndarray:
        c0 = np.asarray(c0, float)
        mu = self.mu(stress)
        sf0 = norm.sf((np.log(c0) - mu) / self.sigma)
        sf1 = norm.sf((np.log(c0 + np.asarray(horizon_cycles, float)) - mu) / self.sigma)
        return np.where(sf0 > 1e-300, 1.0 - sf1 / np.maximum(sf0, 1e-300), 1.0)


def fit_lognormal(time, stress, event) -> LogNormal:
    time, stress, event = (np.asarray(x, float) for x in (time, stress, event))
    if event.sum() < MIN_EVENTS:
        raise ValueError(f"Need at least {MIN_EVENTS} finished intervals, have {int(event.sum())}")
    lt, ls = np.log(time), np.log(stress)

    def nll(p):
        a, b, ln_sigma = p
        sigma = np.exp(ln_sigma)
        z = (lt - (a + b * ls)) / sigma
        ll = event * (norm.logpdf(z) - ln_sigma - lt) + (1 - event) * norm.logsf(z)
        return -ll.sum()

    b0, a0 = np.polyfit(ls[event == 1], lt[event == 1], 1)
    r = minimize(nll, [a0, b0, np.log(0.2)], method="BFGS")
    a, b, ln_sigma = r.x
    return LogNormal(float(a), float(b), float(np.exp(ln_sigma)), int(event.sum()), int((event == 0).sum()))


def _memo(fit):
    """Same data in, same fit out: fits are deterministic, so repeated calls reuse the result."""
    @lru_cache(maxsize=512)
    def cached(t: bytes, s: bytes, e: bytes):
        return fit(np.frombuffer(t), np.frombuffer(s), np.frombuffer(e))

    def wrapper(time, stress, event):
        return cached(*(np.ascontiguousarray(x, dtype=float).tobytes() for x in (time, stress, event)))
    return wrapper


FAMILIES = {"weibull": _memo(fit_weibull), "lognormal": _memo(fit_lognormal)}
FAMILY = "lognormal"  # chosen on development seeds 101-110 (lower bias and error than weibull); see docs


def spells(view: dict[str, pd.DataFrame], year_index: int) -> pd.DataFrame:
    """One row per finished interval plus one censored row per engine's current interval.

    Columns: esn, time (cycles), stress (cycle-weighted average over the interval), event.
    For the current interval, stress is the average so far and ``stress_now`` is last year's.
    """
    t = year_start(year_index)
    v, ey, eng = view["Visits"], view["EngineYears"], view["Engines"]
    done = v[["esn", "interval_cycles", "avg_stress"]].rename(columns={"interval_cycles": "time", "avg_stress": "stress"})
    done = done.assign(event=1, stress_now=np.nan, cpm=np.nan)
    rows = []
    for e in eng.itertuples():
        past = v[v["esn"] == e.esn]["visit_date"]
        last = past.max() if len(past) else pd.Timestamp(e.prev_visit_date)
        sy = dict(zip(ey[ey["esn"] == e.esn]["year"], ey[ey["esn"] == e.esn]["avg_stress"]))
        months, wsum, cur = 0.0, 0.0, last
        while cur < t:
            end = min(t, pd.Timestamp(year=cur.year + 1, month=1, day=1))
            s = float(e.stress_pre) if cur.year < FIRST_YEAR else sy[cur.year - FIRST_YEAR + 1]
            m = (end - cur).days / 30.4
            months, wsum, cur = months + m, wsum + m * s, end
        c0 = float(e.cycles_per_month) * months
        rows.append({"esn": e.esn, "time": c0, "stress": wsum / months if months else sy[year_index - 1], "event": 0,
                     "stress_now": sy[year_index - 1], "cpm": float(e.cycles_per_month)})
    return pd.concat([done, pd.DataFrame(rows)], ignore_index=True)


def _project_stress(model, c0, s_td, s_now):
    """Average stress over the whole interval: so far at s_td, the rest (about its median) at s_now.

    Works on arrays (one entry per engine).
    """
    c0, s_td, s_now = (np.asarray(x, float) for x in (c0, s_td, s_now))
    s = s_now.copy()
    for _ in range(4):
        x = model.remaining(c0, s, 0.5)
        tot = c0 + x
        s = np.where(tot > 0, (c0 * s_td + x * s_now) / np.where(tot > 0, tot, 1.0), s_now)
    return s


def calibrate(sp: pd.DataFrame, alpha: float = 0.2, seed: int = 0, family: str | None = None) -> tuple[float, int]:
    """Window scale c (>=0) and number of landmark cases, by engine-grouped cross-fitting."""
    done = sp[sp["event"] == 1].reset_index(drop=True)
    cens = sp[sp["event"] == 0]
    esns = sorted(set(sp["esn"]))
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(esns, rng.permutation(len(esns)) % FOLDS))
    scores = []
    for f in range(FOLDS):
        held = {e for e in esns if fold_of[e] == f}
        train = pd.concat([done[~done["esn"].isin(held)], cens[~cens["esn"].isin(held)]])
        try:
            m = FAMILIES[family or FAMILY](train["time"], train["stress"], train["event"])
        except ValueError:
            continue
        h = done[done["esn"].isin(held)]
        if h.empty:
            continue
        for u in LANDMARKS:
            c0, st = u * h["time"].to_numpy(float), h["stress"].to_numpy(float)
            q10, q50, q90 = (m.remaining(c0, st, p) for p in (0.1, 0.5, 0.9))
            true = h["time"].to_numpy(float) - c0
            scores.extend(np.maximum((q50 - true) / np.maximum(q50 - q10, 1e-6), (true - q50) / np.maximum(q90 - q50, 1e-6)))
    if len(scores) < 30:
        return 1.0, len(scores)
    s = np.sort(scores)
    k = int(np.ceil((len(s) + 1) * (1 - alpha))) - 1
    return float(max(s[min(k, len(s) - 1)], 0.05)), len(s)


def predict(view: dict[str, pd.DataFrame], year_index: int, family: str | None = None) -> tuple[pd.DataFrame, object, float]:
    """Per engine: median date, model window, calibrated window, P(removal within 12 months)."""
    t = year_start(year_index)
    sp = spells(view, year_index)
    m = FAMILIES[family or FAMILY](sp["time"], sp["stress"], sp["event"])
    c, _ = calibrate(sp, family=family)
    cur = sp[sp["event"] == 0].reset_index(drop=True)
    c0, cpm = cur["time"].to_numpy(float), cur["cpm"].to_numpy(float)
    s_cov = _project_stress(m, c0, cur["stress"].to_numpy(float), cur["stress_now"].to_numpy(float))
    q10, q50, q90 = (m.remaining(c0, s_cov, p) for p in (0.1, 0.5, 0.9))
    lo_c, hi_c = q50 - c * (q50 - q10), q50 + c * (q90 - q50)
    p12 = m.p_within(c0, s_cov, 12 * cpm)

    def at(x):
        return [(t + pd.Timedelta(days=max(float(v), 0.0) / k * 30.4)).normalize() for v, k in zip(x, cpm)]

    return pd.DataFrame({"esn": cur["esn"], "predicted": at(q50), "window_early": at(q10), "window_late": at(q90),
                         "cal_early": at(lo_c), "cal_late": at(hi_c), "stress_cov": np.round(s_cov, 3),
                         "p_remove_12m": np.asarray(p12, float)}), m, c
