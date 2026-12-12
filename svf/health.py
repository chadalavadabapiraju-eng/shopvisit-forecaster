"""Public synthetic fixtures, with an explicit opt-in local NASA research mode."""
import os
from functools import lru_cache
import numpy as np
import pandas as pd
from .fleet import CMAPSS_TEST_UNITS


def health_source():
    source = os.environ.get("SVF_HEALTH_SOURCE", "synthetic")
    if source not in ("synthetic", "cmapss"):
        raise ValueError("SVF_HEALTH_SOURCE must be synthetic or cmapss")
    return source


@lru_cache(maxsize=2)
def health_bundle(source):
    if source == "synthetic":
        return {"source": source, "rmse": 19.0, "uncertainty_basis": "Assumed demo spread, not measured model error"}
    if source != "cmapss":
        raise ValueError("Unknown health source")
    from .rul_model import load_bundle
    return {**load_bundle(), "source": source}


def health_predictions(source):
    if source == "synthetic":
        # Authored fixture values, not extracted from NASA sensor data or a trained model.
        return pd.DataFrame({"unit": CMAPSS_TEST_UNITS,
                             "pred_rul": [12.0 if unit == 32 else 24.0 if unit == 76 else 125.0
                                          for unit in CMAPSS_TEST_UNITS]})
    from .rul_model import predict_test_units
    return predict_test_units(health_bundle(source))


@lru_cache(maxsize=2)
def health_features(source):
    if source not in ("synthetic", "cmapss"):
        raise ValueError("Unknown health source")
    from .rul_model import SENSOR_LABELS
    if source == "cmapss":
        from .rul_model import load, add_features
        return add_features(load("test"))
    rows = []
    for unit in CMAPSS_TEST_UNITS:
        cycles = np.arange(1, 101)
        for cycle in cycles:
            row = {"unit": unit, "cycle": cycle}
            for i, sensor in enumerate(SENSOR_LABELS):
                row[sensor] = 100 + i * 20 + cycle * (0.12 if unit in (32, 76) else .01) + np.sin(cycle * .4 + i)
            rows.append(row)
    frame = pd.DataFrame(rows)
    for sensor in SENSOR_LABELS:
        frame[sensor + "_mean"] = frame.groupby("unit")[sensor].transform(lambda s: s.rolling(10, min_periods=1).mean())
    return frame
