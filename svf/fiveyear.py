"""A frozen, pre-recorded five-year synthetic history in an Excel workbook.

Calendar years 2021-2025 are "Year 1" to "Year 5". The workbook is generated once from a
fixed seed, written to ``data/five_year_history.xlsx`` and then treated as READ-ONLY:

* a SHA-256 of the sheet contents is stored next to it (``.sha256``) and inside README;
* ``load_frozen`` refuses to return data whose hash differs, so a edited or regenerated
  file cannot silently change a backtest;
* the walk-forward test (``svf/walkforward.py``) only ever reads it.

Everything is FICTIONAL. The generator's hidden truth (how wear scales with stress, how
long an interval allows) is not stored in the file, only what an operator would record:
dates, cycles, stress ratings and costs.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd

from .forecast import WORKSCOPE_COST
from .history import BETA_TRUE, CUSTOMERS

FIRST_YEAR = 2021
N_YEARS = 5
N_ENGINES = 80
SEED = 2024
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "five_year_history.xlsx"
SHEETS = ("Engines", "EngineYears", "Visits")


def year_start(year_index: int) -> pd.Timestamp:
    """Start of data Year ``year_index`` (1-based)."""
    return pd.Timestamp(year=FIRST_YEAR + year_index - 1, month=1, day=1)


def build_five_year_data(seed: int = SEED, n_engines: int = N_ENGINES, years: int = N_YEARS) -> dict[str, pd.DataFrame]:
    """Simulate the fleet month by month and return the three sheets as DataFrames.

    Engines: esn, aircraft, customer, cycles_per_month, stress_pre, prev_visit_date,
             cslsv_at_start.
    EngineYears: esn, year, avg_stress, cycles_flown.
    Visits: esn, visit_date, year, interval_cycles, avg_stress, workscope, actual_cost_usd_m.
    ``years`` extends the simulation (used only for development sets that need long follow-up;
    the frozen workbook uses the default 5, and extra years change draws for later engines).
    A visit's interval_cycles / avg_stress describe the on-wing interval that ENDED there,
    including any part of it that began before Year 1.
    """
    rng = np.random.default_rng(seed)
    start = year_start(1)
    engines, eyears, visits = [], [], []
    names = list(WORKSCOPE_COST)
    for i in range(n_engines):
        esn = f"FY-{700000 + i * 13}"
        cpm = float(rng.uniform(140, 230))
        s_pre = float(np.clip(np.exp(rng.normal(0, 0.18)), 0.7, 1.5))
        limit = float(rng.uniform(6000, 9500) * np.exp(rng.normal(0, 0.08)))  # allowed wear at stress 1.0
        wear = float(rng.uniform(0.05, 0.95) * limit)
        cyc = wear / s_pre ** BETA_TRUE  # cycles flown so far in this interval at s_pre
        cs_sum = cyc * s_pre
        prev = (start - pd.Timedelta(days=cyc / cpm * 30.4)).date()
        engines.append({"esn": esn, "aircraft": f"VT-F{i // 2:02d}", "customer": CUSTOMERS[(i // 2) % 3],
                        "cycles_per_month": round(cpm, 1), "stress_pre": round(s_pre, 3),
                        "prev_visit_date": prev, "cslsv_at_start": int(cyc)})
        for y in range(1, years + 1):
            s_y = float(np.clip(s_pre * np.exp(rng.normal(0, 0.08)), 0.6, 1.7))
            flown = 0.0
            for m in range(12):
                month = pd.Timestamp(year=FIRST_YEAR + y - 1, month=m + 1, day=1)
                days = month.days_in_month
                c = cpm * (days / 30.4) * float(np.exp(rng.normal(0, 0.03)))
                dw = c * s_y ** BETA_TRUE
                if wear + dw >= limit:  # removal inside this month
                    f = (limit - wear) / dw
                    c_part = c * f
                    cyc, cs_sum = cyc + c_part, cs_sum + c_part * s_y
                    scope = str(rng.choice(names, p=[0.45, 0.40, 0.15]))
                    lo, hi = WORKSCOPE_COST[scope]
                    cost = float(rng.uniform(lo, hi)) + (float(rng.uniform(1, 5)) if scope.startswith("Full") else 0.0)
                    visits.append({"esn": esn, "visit_date": (month + pd.Timedelta(days=f * days)).date(),
                                   "year": y, "interval_cycles": int(cyc), "avg_stress": round(cs_sum / cyc, 3),
                                   "workscope": scope, "actual_cost_usd_m": round(cost, 2)})
                    flown += c_part
                    # a fresh interval starts with the rest of this month
                    rest = c - c_part
                    limit = float(rng.uniform(6000, 9500) * np.exp(rng.normal(0, 0.08)))
                    wear, cyc, cs_sum = rest * s_y ** BETA_TRUE, rest, rest * s_y
                    flown += rest
                else:
                    wear += dw
                    cyc += c
                    cs_sum += c * s_y
                    flown += c
            eyears.append({"esn": esn, "year": y, "avg_stress": round(s_y, 3), "cycles_flown": int(flown)})
    out = {"Engines": pd.DataFrame(engines), "EngineYears": pd.DataFrame(eyears),
           "Visits": pd.DataFrame(visits).sort_values(["visit_date", "esn"]).reset_index(drop=True)}
    for df in out.values():
        for c in df.columns:
            if "date" in c:
                df[c] = pd.to_datetime(df[c])
    return out


def canonical(data: dict[str, pd.DataFrame]) -> bytes:
    """Stable text form of the three sheets (dates as ISO strings) used for hashing."""
    buf = io.StringIO()
    for name in SHEETS:
        df = data[name].copy()
        for c in df.columns:
            if "date" in c:
                df[c] = pd.to_datetime(df[c]).dt.strftime("%Y-%m-%d")
        buf.write(f"## {name}\n")
        df.to_csv(buf, index=False, float_format="%.6g", lineterminator="\n")
    return buf.getvalue().encode()


def data_hash(data: dict[str, pd.DataFrame]) -> str:
    return hashlib.sha256(canonical(data)).hexdigest()


def write_frozen(path: Path = DATA_PATH, data: dict[str, pd.DataFrame] | None = None, overwrite: bool = False) -> str:
    """Write the workbook, its sidecar hash and a README sheet. Refuses to overwrite."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} is frozen; pass overwrite=True only to regenerate on purpose")
    data = data or build_five_year_data()
    digest = data_hash(data)
    readme = pd.DataFrame({"item": ["Status", "Years", "Rows", "SHA-256 of Engines+EngineYears+Visits", "Origin", "Rule"],
                           "value": ["FROZEN - do not edit; changes break the checksum",
                                     f"Year 1-5 = calendar {FIRST_YEAR}-{FIRST_YEAR + N_YEARS - 1}",
                                     ", ".join(f"{k}: {len(data[k])}" for k in SHEETS), digest,
                                     "Synthetic and fictional; generated from a fixed seed by svf/fiveyear.py",
                                     "Walk-forward tests read this file and never write to it"]})
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        readme.to_excel(xw, sheet_name="README", index=False)
        for name in SHEETS:
            data[name].to_excel(xw, sheet_name=name, index=False)
        for ws in xw.book.worksheets:  # soft lock: protected sheets (no password)
            ws.protection.sheet = True
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = 18
    path.with_suffix(".sha256").write_text(digest + "\n", encoding="utf-8")
    return digest


def load_frozen(path: Path = DATA_PATH, verify: bool = True) -> dict[str, pd.DataFrame]:
    path = Path(path)
    data = {n: pd.read_excel(path, sheet_name=n) for n in SHEETS}
    for df in data.values():
        for c in df.columns:
            if "date" in c:
                df[c] = pd.to_datetime(df[c])
    if verify:
        expected = path.with_suffix(".sha256").read_text(encoding="utf-8").strip()
        if data_hash(data) != expected:
            raise ValueError(f"{path.name} does not match its recorded checksum: the frozen data was changed")
    return data


def asof_view(data: dict[str, pd.DataFrame], year_index: int) -> dict[str, pd.DataFrame]:
    """Only what was recorded before the start of Year ``year_index``.

    Visits dated on or after the checkpoint and EngineYears from that year onward are dropped.
    Engines (static attributes and the pre-Year-1 state) is known at any time. Every predictor
    must read through this view, never the full workbook. The frozen file records the event
    date only, so the event date is used as the recorded-on date; real data should carry a
    separate recorded-on column and filter on it.
    """
    t = year_start(year_index)
    v, ey = data["Visits"], data["EngineYears"]
    return {"Engines": data["Engines"].copy(), "Visits": v[v["visit_date"] < t].reset_index(drop=True),
            "EngineYears": ey[ey["year"] < year_index].reset_index(drop=True)}
