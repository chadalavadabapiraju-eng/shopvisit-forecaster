"""Synthetic demo fleet.

Everything here is FICTIONAL and generated from a fixed seed: engine serial
numbers, operator, LLP life limits and EGT margins are illustrative values
chosen to look realistic. They are NOT taken from any engine manual,
operator, or MRO customer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

OPERATOR = "SkyBharat Airways (fictional)"
ENGINE_TYPE = "CFM56-7B26 (illustrative)"

# Illustrative life-limited parts and limits (cycles). Not from the CFM manual.
LLP_CATALOG = [
    ("Fan disk", 30000, 0.85),
    ("Fan shaft", 30000, 0.40),
    ("Booster spool", 30000, 0.55),
    ("HPC stage 1-2 spool", 20000, 1.30),
    ("HPC stage 3 disk", 20000, 0.90),
    ("HPC stage 4-9 spool", 20000, 1.60),
    ("HPT front shaft", 20000, 0.70),
    ("HPT stage 1 disk", 20000, 1.40),
    ("HPT rear shaft", 20000, 0.60),
    ("LPT stage 1 disk", 25000, 0.75),
    ("LPT shaft", 25000, 0.65),
]  # (part, life limit cycles, illustrative list price USD M)

N_AIRCRAFT = 10
# C-MAPSS test units used as each engine's health-monitoring feed. Units 32 and 76
# show clear degradation; the rest are healthy, which is what a real fleet looks like.
CMAPSS_TEST_UNITS = [1, 2, 32, 6, 7, 9, 10, 11, 12, 76, 13, 14, 15, 19, 22, 23, 25, 26, 33, 39]


@dataclass
class Engine:
    esn: str
    aircraft: str
    position: int
    csn: int  # cycles since new
    tsn: int  # hours since new
    cslsv: int  # cycles since last shop visit
    last_sv: date
    cycles_per_month: int
    llps: pd.DataFrame
    egt_history: pd.DataFrame  # columns: date, cslsv, egt_margin_c
    cmapss_unit: int
    egt_after_sv: float = 0.0
    notes: list[str] = field(default_factory=list)


def build_fleet(today: date, seed: int = 42) -> list[Engine]:
    rng = np.random.default_rng(seed)
    engines: list[Engine] = []
    for i in range(N_AIRCRAFT * 2):
        ac = f"VT-SB{chr(65 + i // 2)}"
        pos = i % 2 + 1
        esn = f"DEMO-{890100 + i * 37}"
        cpm = int(rng.integers(120, 210))  # cycles / month
        csn = int(rng.integers(14000, 34000))
        tsn = int(csn * rng.uniform(1.6, 2.2))
        cslsv = int(rng.integers(1500, 9500))
        months_since_sv = cslsv / cpm
        last_sv = (pd.Timestamp(today) - pd.DateOffset(days=int(months_since_sv * 30.4))).date()

        # LLPs: some replaced at the last shop visit, others original.
        rows = []
        for part, limit, price in LLP_CATALOG:
            replaced = csn > limit * 0.6 and rng.random() < 0.6
            part_csn = cslsv + int(rng.integers(0, 3000)) if replaced else min(csn, int(limit * rng.uniform(0.30, 0.88)))
            rows.append({
                "part": part,
                "life_limit": limit,
                "part_csn": part_csn,
                "remaining": limit - part_csn,
                "list_price_usd_m": price,
            })
        llps = pd.DataFrame(rows)

        # EGT margin: restored at SV, then deteriorates (fast early, then linear) + noise.
        egt0 = float(rng.uniform(55, 80))
        rate = float(rng.uniform(2.2, 5.5))  # °C per 1000 cycles
        n_pts = 24
        pts = np.linspace(max(0, cslsv - 24 * cpm), cslsv, n_pts)
        margin = egt0 - 6 * (1 - np.exp(-pts / 800)) - rate * pts / 1000 + rng.normal(0, 1.2, n_pts)
        dates = [(pd.Timestamp(today) - pd.DateOffset(months=n_pts - 1 - k)).date() for k in range(n_pts)]
        egt = pd.DataFrame({"date": dates, "cslsv": pts.astype(int), "egt_margin_c": margin.round(1)})

        engines.append(Engine(
            esn=esn, aircraft=ac, position=pos, csn=csn, tsn=tsn, cslsv=cslsv, last_sv=last_sv,
            cycles_per_month=cpm, llps=llps, egt_history=egt, cmapss_unit=CMAPSS_TEST_UNITS[i], egt_after_sv=round(egt0, 1),
        ))
    return engines
