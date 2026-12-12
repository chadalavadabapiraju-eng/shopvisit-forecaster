"""MCP server: exposes the engine shop visit forecast to Claude (or any MCP client) as read-only tools.

Run directly:      python mcp_server/server.py
Claude Desktop:    see docs/02-mcp-server.md
Uses MCP Python SDK v2 (MCPServer, formerly FastMCP).
"""
from __future__ import annotations

import math
import re
import sys
from datetime import date
from pathlib import Path

# Allow "python mcp_server/server.py" from anywhere (Claude Desktop starts it from its own folder).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
from mcp.server.mcpserver import MCPServer  # noqa: E402
from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402
from mcp_types import ToolAnnotations  # noqa: E402

from svf.service import Snapshot, build_snapshot, default_plan_date, default_params, scenario_id
from svf.forecast import params_dict, spare_coverage  # noqa: E402

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)
ESN_RE = re.compile(r"^[A-Z0-9-]{4,20}$")
MAX_RANGE_DAYS = 3660  # ~10 years: keeps responses small

mcp = MCPServer(
    name="shop-visit-forecaster",
    instructions=(
        "Read-only access to a FICTIONAL demo fleet's engine shop visit forecast "
        "(20 engines, illustrative costs and LLP limits). Use list_engines or get_fleet_summary first, "
        "then drill into an engine with get_engine_forecast or get_llp_status. "
        "Costs are illustrative USD millions. Never present this data as a real airline's."
    ),
)

_snap: Snapshot | None = None
_snap_key: str | None = None


def snap() -> Snapshot:
    """Refresh when the planning date or shared assumptions change."""
    global _snap, _snap_key
    today, params = default_plan_date(), default_params()
    key = scenario_id(today, params)
    if _snap is None or key != _snap_key:
        _snap = build_snapshot(today, params)
        _snap_key = key
    return _snap


# ---------------- helpers ----------------
# ToolError = a deliberate, safe message the model is allowed to see (bad input).
# Any other exception is treated as a crash: the client only gets a generic error, details stay in server logs.
def _clean(v):
    """Make values JSON-safe: dates -> ISO strings, infinity/NaN -> None, numpy -> python."""
    if v is None:
        return None
    if isinstance(v, (date, pd.Timestamp)):
        return str(v)[:10]
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float):
        return None if (math.isinf(v) or math.isnan(v)) else round(v, 2)
    return v


def _check_esn(esn: str) -> str:
    esn = (esn or "").strip().upper()
    if not ESN_RE.match(esn):
        raise ToolError("ESN must be 4-20 letters, digits or dashes, e.g. DEMO-890433.")
    if snap().engine(esn) is None:
        raise ToolError(f"Unknown ESN '{esn}'. Call list_engines to see valid serial numbers.")
    return esn


def _parse_date(s: str, name: str) -> date:
    try:
        return date.fromisoformat(s.strip())
    except Exception:
        raise ToolError(f"{name} must be YYYY-MM-DD, got '{s}'.") from None


# ---------------- tools ----------------
@mcp.tool(annotations=READ_ONLY)
def get_fleet_summary() -> dict:
    """Fleet-level overview: planning date, engine count, shop visits and budget in the next 12 and 36 months,
    the next removal, and the number of spare engine shortfall windows."""
    s = snap()
    fc = s.forecast
    sv = pd.to_datetime(fc.sv_date)
    t0 = pd.Timestamp(s.today)

    def window(months: int) -> dict:
        d = fc[sv < t0 + pd.DateOffset(months=months)]
        return {"shop_visits": len(d),
                "budget_usd_m": [round(d.cost_low_usd_m.sum(), 1), round(d.cost_high_usd_m.sum(), 1)]}

    first = fc.iloc[0]
    return {
        "planning_date": str(s.today),
        "scenario_id": s.scenario_id, "planning_parameters": params_dict(s.params),
        "fleet": "SkyBharat Airways (fictional demo)",
        "engines": len(fc),
        "next_12_months": window(12),
        "next_36_months": window(36),
        "next_removal": {"esn": first.esn, "aircraft": first.aircraft, "date": _clean(first.sv_date), "driver": first.driver},
        "spare_shortfall_windows": len(s.shortfalls),
        "note": "Illustrative costs (USD millions, low-high band).",
    }


@mcp.tool(annotations=READ_ONLY)
def list_engines() -> list[dict]:
    """All engines with aircraft, position, next shop visit date and removal driver, soonest first."""
    return [{"esn": r.esn, "aircraft": r.aircraft, "position": int(r.position),
             "next_shop_visit": _clean(r.sv_date), "driver": r.driver} for r in snap().forecast.itertuples()]


@mcp.tool(annotations=READ_ONLY)
def get_engine_forecast(esn: str) -> dict:
    """Full forecast for one engine: next shop visit date with early/late window, the removal driver,
    cycles until each driver forces removal, workscope, LLPs to replace and the cost band."""
    r = snap().row(_check_esn(esn))
    keys = ["esn", "aircraft", "position", "cycles_per_month", "csn", "cslsv", "last_sv", "sv_date", "sv_date_early",
            "sv_date_late", "window_basis", "driver", "cycles_to_sv", "cycles_to_sv_exact", "egt_margin_now", "egt_rate_per_1000", "cycles_to_egt",
            "min_llp_part", "min_llp_remaining", "cycles_to_llp", "health_rul_sim", "cycles_to_health", "workscope",
            "llps_to_replace", "cost_low_usd_m", "cost_high_usd_m"]
    out = {k: _clean(r[k]) for k in keys}
    out["cycles_to_sv_exact"] = float(r.cycles_to_sv_exact)
    out["note"] = "cycles_to_* = null means that driver gives no removal signal. Costs are illustrative USD millions."
    return out


@mcp.tool(annotations=READ_ONLY)
def get_llp_status(esn: str) -> dict:
    """Life-limited parts for one engine: cycles used, life limit, cycles remaining, and whether each part
    must be replaced at the next shop visit (remaining life at the visit below the build goal)."""
    s = snap()
    esn = _check_esn(esn)
    e, r = s.engine(esn), s.row(esn)
    llps = e.llps.sort_values("remaining")
    parts = [{"part": p.part, "life_limit": int(p.life_limit), "cycles_used": int(p.part_csn),
              "cycles_remaining": int(p.remaining),
              "replace_at_next_sv": bool(p.remaining - r.cycles_to_sv_exact < s.params.build_goal_cycles)}
             for p in llps.itertuples()]
    return {"esn": esn, "next_shop_visit": _clean(r.sv_date), "build_goal_cycles": s.params.build_goal_cycles,
            "parts": parts, "note": "Life limits are illustrative, not from any engine manual."}


@mcp.tool(annotations=READ_ONLY)
def find_engines_due(start_date: str, end_date: str) -> dict:
    """Engines whose forecast shop visit falls between start_date and end_date (inclusive, YYYY-MM-DD),
    with workscope and the combined cost band."""
    a, b = _parse_date(start_date, "start_date"), _parse_date(end_date, "end_date")
    if b < a:
        raise ToolError("end_date must be on or after start_date.")
    if (b - a).days > MAX_RANGE_DAYS:
        raise ToolError("Date range is limited to 10 years.")
    fc = snap().forecast
    sv = pd.to_datetime(fc.sv_date)
    d = fc[(sv >= pd.Timestamp(a)) & (sv <= pd.Timestamp(b))]
    return {
        "start_date": str(a), "end_date": str(b), "count": len(d),
        "engines": [{"esn": r.esn, "aircraft": r.aircraft, "shop_visit": _clean(r.sv_date),
                     "window": [_clean(r.sv_date_early), _clean(r.sv_date_late)], "driver": r.driver,
                     "workscope": r.workscope, "cost_usd_m": [r.cost_low_usd_m, r.cost_high_usd_m]}
                    for r in d.itertuples()],
        "total_cost_usd_m": [round(d.cost_low_usd_m.sum(), 1), round(d.cost_high_usd_m.sum(), 1)],
    }


@mcp.tool(annotations=READ_ONLY)
def get_spare_shortfalls() -> dict:
    """Periods when more engines are in the shop than there are spare engines (aircraft-on-ground risk)."""
    s = snap()
    cov = spare_coverage(s.forecast, s.params)
    return {"scenario_id": s.scenario_id,
            "coverage_start": _clean(cov.date.min()), "coverage_end": _clean(cov.date.max()),
            "spare_engines": s.params.spare_engines, "shop_turnaround_days": s.params.shop_tat_days,
            "windows": [{k: _clean(v) for k, v in w.items()} for w in s.shortfalls]}


if __name__ == "__main__":
    mcp.run()  # stdio transport: Claude Desktop talks to this process over stdin/stdout
