"""Synthetic history: customers, last year's shop-visit spend, log cards, part master.

EVERYTHING here is FICTIONAL, generated from fixed seeds. The structure-damage
patterns are authored so the flagging method has something to find; they say
nothing about any real engine. Replace these builders with real imports to use
the same analysis on real data (columns are documented on each function).
"""
from __future__ import annotations

import zlib
from datetime import date

import numpy as np
import pandas as pd

from .fleet import Engine
from .forecast import WORKSCOPE_COST

CUSTOMERS = ["Customer A (fictional)", "Customer B (fictional)", "Customer C (fictional)"]

# Part master: structural positions inspected at every induction.
# position_id, description, module, material, part_number (fictional)
PART_MASTER = pd.DataFrame([
    ("FAN-CASE-AFT", "Fan case aft flange", "Fan", "Aluminium", "PN-1001"),
    ("FAN-FRAME-STRUT", "Fan frame strut", "Fan", "Titanium", "PN-1002"),
    ("CRF-MOUNT-3", "Compressor rear frame mount 3", "HPC", "Inconel", "PN-2001"),
    ("CRF-STRUT-7", "Compressor rear frame strut 7", "HPC", "Inconel", "PN-2002"),
    ("CMB-CASE-FWD", "Combustor case forward", "Combustor", "Steel", "PN-3001"),
    ("HPT-SHROUD-SUP", "HPT shroud support", "HPT", "Nickel alloy", "PN-4001"),
    ("HPT-NOZZLE-GUIDE", "HPT nozzle guide vane support", "HPT", "Nickel alloy", "PN-4002"),
    ("LPT-CASE-HOOK", "LPT case hook", "LPT", "Nickel alloy", "PN-5001"),
    ("TRF-STRUT-2", "Turbine rear frame strut 2", "LPT", "Inconel", "PN-5002"),
    ("GBX-MOUNT-LUG", "Accessory gearbox mount lug", "Gearbox", "Aluminium", "PN-6001"),
], columns=["position_id", "description", "module", "material", "part_number"])

# Authored ground truth: base finding probability per inspection, and how strongly
# it rises with cycles since new. Hidden from the flagging code.
_TRUTH = {
    "FAN-CASE-AFT": (0.05, 0.3), "FAN-FRAME-STRUT": (0.08, 0.5),
    "CRF-MOUNT-3": (0.18, 1.2), "CRF-STRUT-7": (0.35, 1.0),
    "CMB-CASE-FWD": (0.10, 0.6), "HPT-SHROUD-SUP": (0.30, 1.4),
    "HPT-NOZZLE-GUIDE": (0.12, 0.8), "LPT-CASE-HOOK": (0.07, 0.4),
    "TRF-STRUT-2": (0.22, 0.9), "GBX-MOUNT-LUG": (0.04, 0.2),
}
# Given a finding: probability of each disposition, and mean labour hours.
_DISPOSITION = {"Blend": (0.55, 6.0), "Repair": (0.30, 28.0), "Replace": (0.15, 60.0)}
_CSN_REF = 30000.0
# Authored ground truth for the stress layer (hidden from the models that learn it):
# on-wing interval scales as stress ** -BETA_TRUE; finding odds scale as stress ** FINDING_EXP_TRUE.
# "Stress rating" 1.0 = fleet-typical conditions (hot/dusty ops, high derate, short sectors > 1.0).
BETA_TRUE = 1.2
FINDING_EXP_TRUE = 0.8


def customer_of(aircraft: str) -> str:
    """Fictional customer for an aircraft registration (stable round-robin)."""
    return CUSTOMERS[(ord(aircraft[-1]) - ord("A")) % len(CUSTOMERS)]


def _rng(seed: int, key: str) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(key.encode())])


def engine_stress_truth(esn: str, seed: int = 7) -> float:
    """Authored long-run stress rating of an engine (fictional; 1.0 = fleet-typical)."""
    return float(np.clip(np.exp(_rng(seed, "stress" + esn).normal(0, 0.18)), 0.7, 1.5))


def build_visit_history(engines: list[Engine], today: date, years: int = 15, seed: int = 7) -> pd.DataFrame:
    """Past shop visits. Columns: esn, aircraft, customer, visit_date, csn_at_visit,
    workscope, actual_cost_usd_m, stress, interval_cycles, interval_complete.

    ``stress`` is the recorded stress rating over the on-wing interval that ENDED at this
    visit and ``interval_cycles`` its length; ``interval_complete`` is False when that
    interval started before the engine's first recorded visit (so it is cut short).
    The most recent visit of each engine is its fleet ``last_sv``; earlier visits are
    generated backwards. Intervals are fictional: about 6,000-9,500 cycles at stress 1.0,
    shorter at higher stress.
    """
    rows = []
    start = pd.Timestamp(today) - pd.DateOffset(years=years)
    names = list(WORKSCOPE_COST)
    for e in engines:
        rng = _rng(seed, e.esn)
        d, csn = pd.Timestamp(e.last_sv), e.csn - e.cslsv
        base_stress = engine_stress_truth(e.esn, seed)
        while d >= start and csn > 0:
            stress = float(np.clip(base_stress * np.exp(rng.normal(0, 0.08)), 0.6, 1.7))
            interval = rng.uniform(6000, 9500) / stress ** BETA_TRUE * float(np.exp(rng.normal(0, 0.08)))
            scope = rng.choice(names, p=[0.45, 0.40, 0.15])
            lo, hi = WORKSCOPE_COST[scope]
            cost = float(rng.uniform(lo, hi))
            if scope.startswith("Full overhaul"):
                cost += float(rng.uniform(1.0, 5.0))  # LLP parts at that visit
            rows.append({"esn": e.esn, "aircraft": e.aircraft, "customer": customer_of(e.aircraft),
                         "visit_date": d.date(), "csn_at_visit": int(csn), "workscope": scope,
                         "actual_cost_usd_m": round(cost, 2), "stress": round(stress, 3),
                         "interval_cycles": int(interval), "interval_complete": bool(csn - interval > 0)})
            d -= pd.Timedelta(days=interval / e.cycles_per_month * 30.4)
            csn -= int(interval)
    return pd.DataFrame(rows).sort_values(["esn", "visit_date"]).reset_index(drop=True)


def build_log_cards(visits: pd.DataFrame, seed: int = 11) -> pd.DataFrame:
    """Induction log cards, one row per (induction, structural position).

    Columns: esn, visit_date, csn_at_visit, stress, position_id, finding (0/1),
    disposition ('None'/'Blend'/'Repair'/'Replace'), labour_hours.
    """
    rows = []
    rng = np.random.default_rng(seed)
    for v in visits.itertuples(index=False):
        for pos, (base, slope) in _TRUTH.items():
            p = min(0.95, base * (1 + slope * v.csn_at_visit / _CSN_REF) * v.stress ** FINDING_EXP_TRUE)
            hit = rng.random() < p
            disp, hours = "None", 0.5
            if hit:
                names = list(_DISPOSITION)
                disp = str(rng.choice(names, p=[_DISPOSITION[n][0] for n in names]))
                hours = float(rng.gamma(4.0, _DISPOSITION[disp][1] / 4.0))
            rows.append({"esn": v.esn, "visit_date": v.visit_date, "csn_at_visit": v.csn_at_visit,
                         "stress": v.stress, "position_id": pos, "finding": int(hit), "disposition": disp,
                         "labour_hours": round(hours, 1)})
    return pd.DataFrame(rows)


def spend_by_customer(visits: pd.DataFrame, start: date, end: date) -> pd.Series:
    """Actual spend (USD M) per customer for visits with start <= visit_date < end."""
    d = pd.to_datetime(visits["visit_date"])
    m = (d >= pd.Timestamp(start)) & (d < pd.Timestamp(end))
    s = visits[m].groupby("customer")["actual_cost_usd_m"].sum()
    return s.reindex(CUSTOMERS, fill_value=0.0).round(2)


def baseline_stress(visits: pd.DataFrame) -> dict[str, float]:
    """Each engine's recorded average stress rating (what its history implicitly assumed)."""
    return visits.groupby("esn")["stress"].mean().round(3).to_dict()
