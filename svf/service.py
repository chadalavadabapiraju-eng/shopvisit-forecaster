"""One place that builds the fleet forecast.

The Streamlit app, the MCP server and the eval harness all call this, so they
always see the same numbers.
"""
from __future__ import annotations

import os
import hashlib
import json
from pathlib import Path
from dataclasses import dataclass, replace, field
from datetime import date
from functools import lru_cache

import pandas as pd

from .fleet import Engine, build_fleet
from .health import health_source, health_bundle, health_predictions
from .forecast import Params, forecast_fleet, shortfall_windows, spare_coverage, params_dict


def default_plan_date() -> date:
    """Planning date: SVF_PLAN_DATE=YYYY-MM-DD if set (used by evals), else today."""
    v = os.environ.get("SVF_PLAN_DATE")
    return date.fromisoformat(v) if v else date.today()


def default_params() -> Params:
    """Optional shared JSON assumptions for app, MCP and eval entry points."""
    path = os.environ.get("SVF_SCENARIO_FILE")
    return Params(**json.loads(Path(path).read_text(encoding="utf-8"))) if path else Params()


def scenario_id(today: date, params: Params, source: str | None = None) -> str:
    # Numerically identical JSON values (100 and 100.0) identify the same plan.
    payload = json.dumps({"today": str(today), "health_source": source or health_source(), "params": {k: float(v) for k, v in params_dict(params).items()}}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def sync_chat_scenario(state, identity: str) -> bool:
    """Drop old answers before they can be reused with different assumptions."""
    changed = state.get("scenario_id") != identity
    if changed:
        state["chat"] = []
        state["scenario_id"] = identity
    return changed


def analysis_scenario(base_id: str, **controls) -> tuple[str, dict]:
    """Identify the full analysis inputs independently of baseline copilot context."""
    def canonical(value):
        if isinstance(value, dict):
            return {key: canonical(v) for key, v in sorted(value.items())}
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        return value
    manifest = canonical({"base_scenario": base_id, "controls": controls})
    payload = json.dumps(manifest, sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest(), manifest


@dataclass
class Snapshot:
    today: date
    params: Params
    engines: list[Engine]
    forecast: pd.DataFrame
    shortfalls: list[dict]
    source: str = field(default_factory=health_source)

    @property
    def scenario_id(self) -> str:
        return scenario_id(self.today, self.params, self.source)

    def engine(self, esn: str) -> Engine | None:
        esn = esn.strip().upper()
        return next((e for e in self.engines if e.esn.upper() == esn), None)

    def row(self, esn: str) -> pd.Series | None:
        m = self.forecast[self.forecast.esn.str.upper() == esn.strip().upper()]
        return None if m.empty else m.iloc[0]


@lru_cache(maxsize=8)
def _bundle_and_preds(source=None):
    source = source or health_source()
    return health_bundle(source), health_predictions(source)


def build_snapshot(today: date | None = None, params: Params | None = None) -> Snapshot:
    today = today or default_plan_date()
    bundle, preds = _bundle_and_preds(health_source())
    p = params or default_params()
    # Always use the health source's measured error or explicit synthetic spread rather than a stale default.
    p = replace(p, rul_rmse=bundle["rmse"])
    engines = build_fleet(today)
    fc = forecast_fleet(engines, preds, today, p)
    gaps = shortfall_windows(spare_coverage(fc, p))
    return Snapshot(today=today, params=p, engines=engines, forecast=fc, shortfalls=gaps)
