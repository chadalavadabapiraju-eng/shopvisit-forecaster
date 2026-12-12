"""Next-year spend by customer versus last year, and what-if levers that reduce it.

Each lever is a change to the planning assumptions that is re-run through the same
forecast engine, so every number comes from the model and not from a rule of thumb.
Only each engine's NEXT visit is forecast, so "next year" excludes repeat visits.
Costs are illustrative bands (midpoint used); results use synthetic data and are
not validated against real invoices.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import date

import pandas as pd

from .fleet import Engine
from .forecast import Params, forecast_fleet
from .health import health_predictions, health_source
from .history import CUSTOMERS, customer_of, spend_by_customer

# name -> (what changes, risk to accept). Overrides are applied to the base Params.
LEVERS = {
    "Lower EGT floor by 2 °C": ({"egt_floor_c": -2.0},
                               "Run engines closer to the performance limit; higher risk of unscheduled removal."),
    "Lower LLP build goal by 2,000 cycles": ({"build_goal_cycles": -2000},
                                              "Fewer parts replaced now; the next visit may need more LLPs sooner."),
    "Halve the LLP stub buffer": ({"llp_stub_buffer": "half"},
                                  "Less margin before an LLP hits its life limit; tighter scheduling."),
}


def _apply(base: Params, change: dict) -> Params:
    kw = {}
    for k, v in change.items():
        cur = getattr(base, k)
        # Imported build goals may be below the UI's former 5,000-cycle floor.
        # Preserve Params' positive-life constraint when applying the saving lever.
        floor = 1 if k == "build_goal_cycles" else 0
        kw[k] = int(cur // 2) if v == "half" else type(cur)(max(floor, cur + v))
    return replace(base, **kw)


def _forecast(engines: list[Engine], today: date, params: Params) -> pd.DataFrame:
    fc = forecast_fleet(engines, health_predictions(health_source()), today, params)
    fc["customer"] = fc["aircraft"].map(customer_of)
    fc["cost_mid_usd_m"] = (fc["cost_low_usd_m"] + fc["cost_high_usd_m"]) / 2
    return fc


def _spend(fc: pd.DataFrame, today: date, months: int) -> pd.Series:
    end = pd.Timestamp(today) + pd.DateOffset(months=months)
    m = pd.to_datetime(fc["sv_date"]) < end
    return fc[m].groupby("customer")["cost_mid_usd_m"].sum().reindex(CUSTOMERS, fill_value=0.0)


def spend_comparison(engines: list[Engine], visits: pd.DataFrame, today: date, params: Params,
                     levers: dict | None = None) -> pd.DataFrame:
    """One row per customer and scenario (Baseline plus each lever, plus all combined).

    Columns: customer, scenario, last_year_usd_m, avg_3y_usd_m, reference_usd_m,
    reference_basis, next_12m_usd_m, next_36m_usd_m, change_vs_reference_pct,
    saving_vs_baseline_12m_pct_of_reference, saving_vs_baseline_36m_usd_m, effect, risk.

    The reference is last year's actual spend. A small fleet has lumpy visits, so a
    customer with no visit last year falls back to its 3-year average per year
    (``reference_basis`` says which); with neither, percentages are None.

    ``effect`` is "saves" when the 36-month cost falls, "timing only" when only the
    12-month cost falls (visits move out of the year, spend is deferred, not removed),
    "costs more" when it rises, otherwise "none".
    """
    levers = LEVERS if levers is None else levers
    last = spend_by_customer(visits, (pd.Timestamp(today) - pd.DateOffset(years=1)).date(), today)
    avg3 = spend_by_customer(visits, (pd.Timestamp(today) - pd.DateOffset(years=3)).date(), today) / 3
    scenarios = {"Baseline": ({}, "")}
    scenarios.update({k: ({"_": v[0]}, v[1]) for k, v in levers.items()})
    combined: dict = {}
    for _, (chg, _) in levers.items():
        combined.update(chg)
    if len(levers) > 1:
        scenarios["All levers combined"] = ({"_": combined}, "Accepts every risk above at once.")

    base_fc = _forecast(engines, today, params)
    base12, base36 = _spend(base_fc, today, 12), _spend(base_fc, today, 36)
    rows = []
    for name, (spec, risk) in scenarios.items():
        fc = base_fc if name == "Baseline" else _forecast(engines, today, _apply(params, spec["_"]))
        s12, s36 = _spend(fc, today, 12), _spend(fc, today, 36)
        for c in CUSTOMERS:
            lastc = float(last[c])
            ref, basis = (lastc, "last 12 months") if lastc > 0 else (float(avg3[c]), "3-year average")
            if ref <= 0:
                basis = "no history"
            d12, d36 = float(base12[c] - s12[c]), float(base36[c] - s36[c])
            rows.append({
                "customer": c, "scenario": name, "last_year_usd_m": round(lastc, 2),
                "avg_3y_usd_m": round(float(avg3[c]), 2), "reference_usd_m": round(ref, 2), "reference_basis": basis,
                "next_12m_usd_m": round(float(s12[c]), 2), "next_36m_usd_m": round(float(s36[c]), 2),
                "change_vs_reference_pct": round(100 * (float(s12[c]) - ref) / ref, 1) if ref > 0 else None,
                "saving_vs_baseline_12m_pct_of_reference": round(100 * d12 / ref, 1) if ref > 0 else None,
                "saving_vs_baseline_36m_usd_m": round(d36, 2),
                "effect": "baseline" if name == "Baseline" else
                          ("saves" if d36 > 0.005 else ("costs more" if d36 < -0.005 else
                           ("timing only" if d12 > 0.005 else "none"))),
                "risk": risk,
            })
    return pd.DataFrame(rows)
