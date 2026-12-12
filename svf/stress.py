"""Two-layer view: deterministic computation first, a learned stress layer on top.

Layer 1 (deterministic, in ``forecast`` plus ``historical_average_table`` here): the
engine's own EGT / LLP / health arithmetic, and a plain historical-average benchmark.
No learning, same inputs always give the same dates.

Layer 2 (learned, this module): given a stress rating per aircraft (1.0 = fleet-typical;
hot or dusty operation, high derate, short sectors push it above 1), estimate

* how the on-wing interval stretches or shrinks: log(interval) = a + b*log(stress),
  fitted on the recorded history, so wear-driven removal cycles move by (rating/baseline)^b;
* how likely each structural position is to show a finding, with a logistic model on
  position, stress and cycles, and which positions deserve an inspection BEFORE the
  planned induction.

LLP life is a hard cycle count, so stress never moves an LLP-driven removal later; it can
only make a wear-driven removal arrive before the LLP one.

Limits (read these): the models are fitted on synthetic history whose stress effect was
authored, so recovering it proves the code works, not that real engines behave this way.
Predictions outside the stress range seen in training are flagged. Intervals are
residual-based approximations. Synthetic data only.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .fleet import Engine
from .history import BETA_TRUE, PART_MASTER, engine_stress_truth
from .forecast import Params

Z80 = 1.2816
MIN_INTERVALS = 20


# ---------------------------------------------------------------- Layer 1
def historical_average_table(engines: list[Engine], visits: pd.DataFrame, fc: pd.DataFrame) -> pd.DataFrame:
    """Plain benchmark: removal when cycles since last visit reach the fleet's mean interval.

    Columns: esn, avg_interval_cycles, cslsv, cycles_left, hist_avg_date, layer1_date,
    gap_days (layer-1 minus benchmark; positive = the computation says later).
    """
    done = visits[visits["interval_complete"]]
    if done.empty:
        raise ValueError("No complete historical intervals")
    avg = float(done["interval_cycles"].mean())
    rows = []
    for r in fc.itertuples():
        left = max(0.0, avg - r.cslsv)
        date_ = (pd.Timestamp(r.sv_date) - pd.Timedelta(days=r.cycles_to_sv / r.cycles_per_month * 30.4)
                 + pd.Timedelta(days=left / r.cycles_per_month * 30.4)).date()
        rows.append({"esn": r.esn, "avg_interval_cycles": round(avg), "cslsv": r.cslsv,
                     "cycles_left": round(left), "hist_avg_date": date_, "layer1_date": r.sv_date,
                     "gap_days": (pd.Timestamp(r.sv_date) - pd.Timestamp(date_)).days})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Layer 2: interval
@dataclass(frozen=True)
class IntervalModel:
    intercept: float
    beta: float          # d log(interval) / d log(stress); negative = more stress, shorter life
    resid_sd: float      # sd of log residuals
    n: int
    r2: float
    stress_min: float
    stress_max: float

    def factor(self, rating: float, baseline: float) -> float:
        """Multiplier on remaining wear-driven cycles when stress moves from baseline to rating."""
        return float((rating / baseline) ** self.beta)

    def in_range(self, rating: float) -> bool:
        return self.stress_min <= rating <= self.stress_max

    def evidence(self) -> str:
        return "High" if self.n >= 50 and self.r2 >= 0.5 else ("Medium" if self.n >= MIN_INTERVALS and self.r2 >= 0.25 else "Low")


def fit_interval_model(visits: pd.DataFrame) -> IntervalModel:
    d = visits[visits["interval_complete"]]
    if len(d) < MIN_INTERVALS:
        raise ValueError(f"Need at least {MIN_INTERVALS} complete intervals, have {len(d)}")
    x, y = np.log(d["stress"].to_numpy(float)), np.log(d["interval_cycles"].to_numpy(float))
    b, a = np.polyfit(x, y, 1)
    res = y - (a + b * x)
    sd = float(np.sqrt(np.sum(res ** 2) / (len(x) - 2)))
    r2 = float(1 - np.sum(res ** 2) / np.sum((y - y.mean()) ** 2))
    return IntervalModel(float(a), float(b), sd, len(d), r2, float(d["stress"].min()), float(d["stress"].max()))


def stress_scenario(fc: pd.DataFrame, ratings: dict[str, float], baseline: dict[str, float],
                    model: IntervalModel, p: Params) -> pd.DataFrame:
    """Layer-2 dates when each engine runs at ``ratings[esn]`` (default: its own baseline).

    Wear-driven cycles (EGT, health) are multiplied by the learned factor; the LLP cycle
    limit is not. The window applies +/- 80% of the model's residual spread to the
    stress-sensitive driver. ``out_of_service`` is the induction date; ``back_in_service``
    adds the shop turnaround.
    """
    rows = []
    for r in fc.itertuples():
        base = baseline.get(r.esn, 1.0)
        rate = float(ratings.get(r.esn, base))
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError("Stress rating must be positive and finite")
        f = model.factor(rate, base)
        d = {"EGT margin": r.cycles_to_egt * f, "LLP limit": float(r.cycles_to_llp), "Health model": r.cycles_to_health * f}
        driver = min(d, key=d.get)
        cyc = d[driver]
        orig = min(r.cycles_to_egt, r.cycles_to_llp, r.cycles_to_health)
        spread = np.exp(Z80 * model.resid_sd)
        lo = cyc if driver == "LLP limit" else cyc / spread
        hi = cyc if driver == "LLP limit" else min(cyc * spread, float(r.cycles_to_llp))
        day = 30.4 / r.cycles_per_month
        date1 = pd.Timestamp(r.sv_date)
        shift = lambda c: (date1 + pd.Timedelta(days=(c - orig) * day)).date()  # noqa: E731
        d2 = shift(cyc)
        rows.append({"esn": r.esn, "aircraft": r.aircraft, "baseline_stress": round(base, 3), "rating": round(rate, 3),
                     "cycle_factor": round(f, 3), "layer1_date": r.sv_date, "layer1_driver": r.driver,
                     "layer2_date": d2, "layer2_early": shift(lo), "layer2_late": shift(hi), "layer2_driver": driver,
                     "layer1_cycles_to_sv": round(orig), "layer2_cycles_to_sv": round(cyc), "shift_days": (pd.Timestamp(d2) - date1).days,
                     "out_of_service": d2, "back_in_service": (pd.Timestamp(d2) + pd.Timedelta(days=p.shop_tat_days)).date(),
                     "outside_training_range": not model.in_range(rate)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Layer 2: structure
POSITIONS = list(PART_MASTER["position_id"])
MODULE_OF = dict(zip(PART_MASTER["position_id"], PART_MASTER["module"]))
MODULES = list(dict.fromkeys(PART_MASTER["module"]))


def _features(position_id, stress, csn) -> np.ndarray:
    pos = np.asarray(position_id)
    onehot = np.stack([(pos == q).astype(float) for q in POSITIONS], axis=1)
    return np.column_stack([onehot, np.log(np.asarray(stress, float)), np.asarray(csn, float) / 30000.0])


@dataclass
class StructureModel:
    models: list           # first is the fit on all data, rest are bootstrap refits
    stress_coef: float     # coefficient on log(stress) in the main fit
    n_cards: int

    def predict(self, position_id, stress, csn) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = _features(position_id, stress, csn)
        main = self.models[0].predict_proba(X)[:, 1]
        boot = np.array([m.predict_proba(X)[:, 1] for m in self.models[1:]]) if len(self.models) > 1 else main[None]
        return main, np.quantile(boot, 0.10, axis=0), np.quantile(boot, 0.90, axis=0)


def fit_structure_model(cards: pd.DataFrame, n_boot: int = 40, seed: int = 0) -> StructureModel:
    if len(cards) < 200 or cards["finding"].nunique() < 2:
        raise ValueError("Not enough log cards to fit")

    def fit(df):
        return LogisticRegression(alpha=0.5, max_iter=500).fit(
            _features(df["position_id"], df["stress"], df["csn_at_visit"]), df["finding"])

    models = [fit(cards)]
    keys = cards.groupby(["esn", "visit_date"]).ngroup()
    ids = keys.unique()
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):  # resample whole inductions so rows from one visit stay together
        pick = rng.choice(ids, len(ids))
        boot = pd.concat([cards[keys == k] for k in pick])
        if boot["finding"].nunique() == 2:
            models.append(fit(boot))
    return StructureModel(models, float(models[0].coef_[0][len(POSITIONS)]), len(cards))


def prioritise_positions(cards: pd.DataFrame, smodel: StructureModel, engines: list[Engine], scen: pd.DataFrame, today: date,
                         module_multiplier: dict[str, float] | None = None,
                         p_threshold: float = 0.35, uplift_threshold: float = 0.10) -> pd.DataFrame:
    """Rank structural positions per engine under the stress scenario.

    p_base: finding probability at the engine's baseline stress and layer-1 cycles.
    p_scenario: probability at the scenario rating (times a per-module multiplier, e.g.
    1.2 for HPT if its sections run hotter) and the layer-2 cycles.
    ``inspect_early`` when p_scenario >= p_threshold or the rise is >= uplift_threshold;
    ``inspect_by`` is the induction date minus a lead time (90 days when p >= 0.5, else 45),
    but never earlier than ``today``.
    """
    mm = module_multiplier or {}
    hours = (cards[cards["finding"] == 1].groupby("position_id")["labour_hours"].mean()).reindex(POSITIONS).fillna(0.0)
    csn_now = {e.esn: e.csn for e in engines}
    rows = []
    for s in scen.itertuples():
        csn1, csn2 = csn_now[s.esn] + s.layer1_cycles_to_sv, csn_now[s.esn] + s.layer2_cycles_to_sv
        mult = np.array([mm.get(MODULE_OF[q], 1.0) for q in POSITIONS])
        pb, _, _ = smodel.predict(POSITIONS, [s.baseline_stress] * len(POSITIONS), [csn1] * len(POSITIONS))
        ps, plo, phi = smodel.predict(POSITIONS, s.rating * mult, [csn2] * len(POSITIONS))
        for i, q in enumerate(POSITIONS):
            up = ps[i] - pb[i]
            early = bool(ps[i] >= p_threshold or up >= uplift_threshold)
            lead = 90 if ps[i] >= 0.5 else 45
            by = max(pd.Timestamp(today), pd.Timestamp(s.layer2_date) - pd.Timedelta(days=lead))
            width = phi[i] - plo[i]
            rows.append({"esn": s.esn, "induction_date": s.layer2_date, "position_id": q,
                         "module": MODULE_OF[q], "p_base": round(float(pb[i]), 3), "p_scenario": round(float(ps[i]), 3),
                         "p_lo80": round(float(plo[i]), 3), "p_hi80": round(float(phi[i]), 3),
                         "uplift": round(float(up), 3), "expected_extra_hours": round(float(ps[i] * hours[q]), 1),
                         "inspect_early": early, "inspect_by": by.date() if early else None,
                         "confidence": "High" if smodel.n_cards >= 500 and width <= 0.20 else
                                       ("Medium" if width <= 0.35 else "Low"),
                         "outside_training_range": not (0.6 <= s.rating * mult[i] <= 1.7)})
    out = pd.DataFrame(rows)
    out["priority_rank"] = out.groupby("esn")["expected_extra_hours"].rank(ascending=False, method="first").astype(int)
    return out.sort_values(["esn", "priority_rank"]).reset_index(drop=True)


def simulate_true_dates(fc: pd.DataFrame, ratings: dict[str, float], seed: int = 0, noise_sd: float = 0.12) -> dict[str, date]:
    """FABRICATED "what really happened" dates for the demo, from the authored hidden truth.

    Wear-driven cycles scale by (rating / true engine stress) ** -BETA_TRUE with log-normal
    noise; LLP cycles do not scale. Used only to score predictions in the prediction log.
    """
    rng = np.random.default_rng(seed)
    out = {}
    for r in fc.itertuples():
        f = (float(ratings.get(r.esn, engine_stress_truth(r.esn))) / engine_stress_truth(r.esn)) ** -BETA_TRUE
        noise = float(np.exp(rng.normal(0, noise_sd)))
        cyc = min(r.cycles_to_egt * f * noise, float(r.cycles_to_llp), r.cycles_to_health * f * noise)
        orig = min(r.cycles_to_egt, r.cycles_to_llp, r.cycles_to_health)
        out[r.esn] = (pd.Timestamp(r.sv_date) + pd.Timedelta(days=(cyc - orig) * 30.4 / r.cycles_per_month)).date()
    return out


def as_forecast(scen: pd.DataFrame) -> pd.DataFrame:
    """Layer-2 dates in the column layout ``PredictionLog.log_plan`` expects."""
    return pd.DataFrame({"esn": scen["esn"], "sv_date": scen["layer2_date"],
                         "sv_date_early": scen["layer2_early"], "sv_date_late": scen["layer2_late"]})
