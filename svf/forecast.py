"""Shop visit forecasting logic.

For each engine, three removal drivers are computed in flight cycles:
  1. EGT margin   - trend of EGT margin vs cycles since last shop visit,
                    projected to a planning floor.
  2. LLP          - lowest remaining life-limited-part life minus a stub buffer.
  3. Health (RUL) - C-MAPSS-trained model's predicted remaining useful life,
                    converted to flight cycles with a configurable scale factor.
The earliest driver wins. Cycles are converted to dates with the engine's
utilisation. Workscope and an illustrative cost band follow from the driver
and from which LLPs would not survive the next on-wing interval.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import date
from numbers import Real, Integral

import numpy as np
import pandas as pd

from .fleet import Engine

# Illustrative shop visit cost bands, USD millions, excluding LLP parts.
WORKSCOPE_COST = {
    "Performance restoration": (3.0, 4.5),
    "Full overhaul + LLP replacement": (4.5, 6.5),
    "Unscheduled removal - investigate": (1.5, 5.0),
}


@dataclass
class Params:
    egt_floor_c: float = 5.0          # remove before EGT margin drops below this
    llp_stub_buffer: int = 500        # remove this many cycles before an LLP hits its limit
    build_goal_cycles: int = 10000    # LLPs with less life than this at the SV get replaced
    health_scale: float = 100.0       # flight cycles per C-MAPSS simulated cycle (assumption)
    health_alert_rul: float = 80.0    # model RUL (sim cycles) below which the health driver is active
    utilisation_factor: float = 1.0   # scale every engine's cycles/month (what-if)
    shop_tat_days: int = 75           # shop turnaround time
    spare_engines: int = 2
    rul_rmse: float = 19.0            # model test RMSE, sim cycles

    def __post_init__(self):
        for name, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("health_scale", "utilisation_factor", "build_goal_cycles"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("llp_stub_buffer", "build_goal_cycles", "shop_tat_days", "spare_engines"):
            if not isinstance(getattr(self, name), Integral):
                raise ValueError(f"{name} must be an integer")


def _egt_driver(e: Engine, p: Params) -> dict:
    h = e.egt_history.sort_values("cslsv").tail(12)
    x, y = h["cslsv"].values.astype(float), h["egt_margin_c"].values
    if len(x) < 3 or len(np.unique(x)) != len(x) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("EGT history needs at least 3 finite readings with distinct cycle values")
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    slope_se = np.sqrt(np.sum(resid**2) / (len(x) - 2) / np.sum((x - x.mean()) ** 2))
    now_margin = slope * e.cslsv + intercept
    if now_margin <= p.egt_floor_c or y[-1] <= p.egt_floor_c:
        return {"egt_margin_now": round(now_margin, 1), "egt_rate_per_1000": round(max(0, -slope * 1000), 2),
                "cycles_to_egt": 0.0, "egt_lo": 0.0, "egt_hi": 0.0}
    if slope >= 0:
        return {"egt_margin_now": round(now_margin, 1), "egt_rate_per_1000": 0.0, "cycles_to_egt": np.inf,
                "egt_lo": np.inf, "egt_hi": np.inf}

    def cyc(s):
        return max(0.0, (now_margin - p.egt_floor_c) / -s) if s < 0 else np.inf

    return {
        "egt_margin_now": round(now_margin, 1),
        "egt_rate_per_1000": round(-slope * 1000, 2),
        "cycles_to_egt": cyc(slope),
        "egt_lo": cyc(slope - 2 * slope_se),  # faster deterioration -> earlier
        "egt_hi": cyc(slope + 2 * slope_se),
    }


def _llp_driver(e: Engine, p: Params) -> dict:
    i = e.llps["remaining"].idxmin()
    rem = int(e.llps.loc[i, "remaining"])
    return {"min_llp_part": e.llps.loc[i, "part"], "min_llp_remaining": rem,
            "cycles_to_llp": max(0, rem - p.llp_stub_buffer)}


def _health_driver(pred_rul_sim: float, p: Params) -> dict:
    if pred_rul_sim >= p.health_alert_rul:  # model sees a healthy engine: no removal signal
        return {"health_rul_sim": round(pred_rul_sim, 1), "cycles_to_health": np.inf, "h_lo": np.inf, "h_hi": np.inf}
    c = pred_rul_sim * p.health_scale
    return {
        "health_rul_sim": round(pred_rul_sim, 1),
        "cycles_to_health": c,
        "h_lo": max(0.0, (pred_rul_sim - p.rul_rmse) * p.health_scale),
        "h_hi": (pred_rul_sim + p.rul_rmse) * p.health_scale,
    }


def _to_date(today: date, cycles: float, cpm: float) -> date | None:
    if not np.isfinite(cycles):
        return None
    return (pd.Timestamp(today) + pd.Timedelta(days=cycles / cpm * 30.4)).date()


def forecast_engine(e: Engine, pred_rul_sim: float, today: date, p: Params) -> dict:
    p.__post_init__()  # also validate parameters mutated after construction
    if not np.isfinite(pred_rul_sim) or pred_rul_sim < 0:
        raise ValueError("Predicted RUL must be finite and nonnegative")
    if not np.isfinite(e.cycles_per_month) or e.cycles_per_month <= 0:
        raise ValueError("Engine cycles_per_month must be positive and finite")
    if not np.isfinite(e.cslsv) or e.cslsv < 0:
        raise ValueError("Engine cslsv must be finite and nonnegative")
    required = {"part", "remaining", "list_price_usd_m"}
    if e.llps.empty or not required.issubset(e.llps.columns) or not e.llps.index.is_unique:
        raise ValueError("LLP data needs parts, remaining life, prices and a unique index")
    for name in ("remaining", "list_price_usd_m"):
        if not np.isfinite(e.llps[name]).all() or (e.llps[name] < 0).any():
            raise ValueError(f"LLP {name} must be finite and nonnegative")
    cpm = e.cycles_per_month * p.utilisation_factor
    egt, llp, hl = _egt_driver(e, p), _llp_driver(e, p), _health_driver(pred_rul_sim, p)

    drivers = {"EGT margin": egt["cycles_to_egt"], "LLP limit": llp["cycles_to_llp"], "Health model": hl["cycles_to_health"]}
    driver = min(drivers, key=drivers.get)
    cyc = drivers[driver]
    lo, hi = {
        "EGT margin": (egt["egt_lo"], egt["egt_hi"]),
        "LLP limit": (cyc, cyc),  # LLP life is a cycle constraint, not cycle uncertainty
        "Health model": (hl["h_lo"], hl["h_hi"]),
    }[driver]
    hi = min(hi, min(v for k, v in drivers.items() if k != driver))  # another driver caps the late date
    hi = min(hi, llp["cycles_to_llp"])
    lo = min(lo, cyc)
    # Scenario dates, not calibrated confidence intervals. Apply +/-10% utilisation
    # to the same cycle constraints: no scenario consumes beyond the LLP buffer.
    early = _to_date(today, lo, cpm * 1.1)
    late = _to_date(today, hi, cpm * 0.9)

    # LLPs that won't last the next on-wing interval get replaced at this visit.
    rem_at_sv = e.llps["remaining"] - cyc
    replace = e.llps[rem_at_sv < p.build_goal_cycles]
    if driver == "Health model":
        scope = "Unscheduled removal - investigate"
    elif driver == "LLP limit":
        scope = "Full overhaul + LLP replacement"
    else:
        scope = "Performance restoration"
    base_lo, base_hi = WORKSCOPE_COST[scope]
    if scope == "Performance restoration" and len(replace):
        scope += " + LLP replacement"  # opportunistic: LLPs that won't last the next interval
    llp_cost = float(replace["list_price_usd_m"].sum())

    return {
        "esn": e.esn, "aircraft": e.aircraft, "position": e.position,
        "cycles_per_month": round(cpm), "csn": e.csn, "cslsv": e.cslsv, "last_sv": e.last_sv,
        "egt_margin_now": egt["egt_margin_now"], "egt_rate_per_1000": egt["egt_rate_per_1000"],
        "cycles_to_egt": egt["cycles_to_egt"],
        "min_llp_part": llp["min_llp_part"], "min_llp_remaining": llp["min_llp_remaining"],
        "cycles_to_llp": llp["cycles_to_llp"],
        "health_rul_sim": hl["health_rul_sim"], "cycles_to_health": hl["cycles_to_health"],
        "driver": driver, "cycles_to_sv": round(cyc), "cycles_to_sv_exact": float(cyc),
        "sv_date": _to_date(today, cyc, cpm),
        "sv_date_early": early, "sv_date_late": late,
        "window_basis": "Scenario range: driver uncertainty and +/-10% utilisation; not a confidence interval",
        "workscope": scope, "llps_to_replace": ", ".join(replace["part"]) or "None",
        "n_llps_to_replace": len(replace),
        "cost_low_usd_m": round(base_lo + llp_cost, 2), "cost_high_usd_m": round(base_hi + llp_cost, 2),
        "cmapss_unit": e.cmapss_unit,
    }


def forecast_fleet(engines: list[Engine], preds: pd.DataFrame, today: date, p: Params) -> pd.DataFrame:
    if not engines:
        return pd.DataFrame(columns=["esn", "sv_date"])
    if not {"unit", "pred_rul"}.issubset(preds.columns) or preds["unit"].duplicated().any():
        raise ValueError("Predictions need unique unit IDs and pred_rul")
    if not set(e.cmapss_unit for e in engines).issubset(set(preds["unit"])):
        raise ValueError("Missing RUL predictions for fleet engines")
    pr = preds.set_index("unit")["pred_rul"]
    rows = [forecast_engine(e, float(pr[e.cmapss_unit]), today, p) for e in engines]
    return pd.DataFrame(rows).sort_values("sv_date").reset_index(drop=True)


def spare_coverage(fc: pd.DataFrame, p: Params, horizon_days: int | None = None) -> pd.DataFrame:
    """Daily occupancy over every visit and its full TAT (return day excluded).

    An explicit horizon may extend coverage, but cannot silently truncate visits.
    """
    p.__post_init__()
    if horizon_days is not None and (isinstance(horizon_days, bool) or not isinstance(horizon_days, int) or horizon_days < 1):
        raise ValueError("horizon_days must be a positive integer")
    if fc.empty:
        return pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"),
                             "engines_in_shop": pd.Series(dtype=int), "shortfall": pd.Series(dtype=int)})
    visits = pd.to_datetime(fc["sv_date"], errors="raise")
    if visits.isna().any():
        raise ValueError("Coverage requires a finite visit date for every engine")
    start = visits.min()
    required = (visits.max() - start).days + max(1, p.shop_tat_days)
    if horizon_days is not None and horizon_days < required:
        raise ValueError(f"horizon_days would truncate shop visits; need at least {required} days")
    days = pd.date_range(start, periods=horizon_days or required, freq="D")
    in_shop = np.zeros(len(days), dtype=int)
    for d in visits:
        s = (pd.Timestamp(d) - days[0]).days
        in_shop[max(0, s): max(0, s + p.shop_tat_days)] += 1
    df = pd.DataFrame({"date": days, "engines_in_shop": in_shop})
    df["shortfall"] = (df["engines_in_shop"] - p.spare_engines).clip(lower=0)
    return df


def shortfall_windows(cov: pd.DataFrame) -> list[dict]:
    out, cur = [], None
    for _, r in cov.iterrows():
        if r["shortfall"] > 0:
            if cur is None:
                cur = {"start": r["date"].date(), "end": r["date"].date(), "max_aog_risk_engines": int(r["shortfall"])}
            else:
                cur["end"] = r["date"].date()
                cur["max_aog_risk_engines"] = max(cur["max_aog_risk_engines"], int(r["shortfall"]))
        elif cur is not None:
            out.append(cur)
            cur = None
    if cur:
        out.append(cur)
    return out


def params_dict(p: Params) -> dict:
    return asdict(p)
