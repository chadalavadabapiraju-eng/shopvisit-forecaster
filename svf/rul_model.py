"""Remaining-useful-life (RUL) model trained on NASA C-MAPSS FD001.

C-MAPSS is NASA's public turbofan degradation simulation dataset. Each
"unit" is one engine run from healthy to failure (train) or cut off at
some point before failure (test, with true RUL given separately).
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import platform
import importlib.metadata

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "cmapss"
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "rul_model.joblib"
MANIFEST_PATH = MODEL_PATH.with_suffix(".json")


def runtime_versions() -> dict:
    return {"python": ".".join(platform.python_version_tuple()[:2]),
            **{name: importlib.metadata.version(name) for name in ("scikit-learn", "numpy", "pandas", "joblib")}}


def dataset_hashes() -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(DATA_DIR.glob("*_FD001.txt"))}

COLS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
# Sensors that carry degradation signal in FD001 (the rest are flat).
SENSORS = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]
SENSOR_LABELS = {
    "s2": "T24 LPC outlet temp (°R)",
    "s3": "T30 HPC outlet temp (°R)",
    "s4": "T50 LPT outlet temp (°R)",
    "s7": "P30 HPC outlet pressure (psia)",
    "s11": "Ps30 HPC static pressure (psia)",
    "s12": "Fuel flow / Ps30 ratio",
}
RUL_CAP = 125  # standard piecewise-linear cap: early life counts as "healthy"
WINDOW = 10


def load(split: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / f"{split}_FD001.txt", sep=r"\s+", header=None, names=COLS)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["unit", "cycle"]).copy()
    g = df.groupby("unit")[SENSORS]
    roll_mean = g.rolling(WINDOW, min_periods=1).mean().reset_index(level=0, drop=True)
    roll_std = g.rolling(WINDOW, min_periods=2).std().reset_index(level=0, drop=True).fillna(0)
    for s in SENSORS:
        df[f"{s}_mean"] = roll_mean[s]
        df[f"{s}_std"] = roll_std[s]
    return df


def feature_cols() -> list[str]:
    return ["cycle"] + SENSORS + [f"{s}_mean" for s in SENSORS] + [f"{s}_std" for s in SENSORS]


def train() -> dict:
    tr = add_features(load("train"))
    max_cycle = tr.groupby("unit")["cycle"].transform("max")
    tr["rul"] = (max_cycle - tr["cycle"]).clip(upper=RUL_CAP)

    model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, random_state=7)
    model.fit(tr[feature_cols()], tr["rul"])

    te = add_features(load("test"))
    last = te.groupby("unit").tail(1).sort_values("unit")
    true_rul = pd.read_csv(DATA_DIR / "RUL_FD001.txt", header=None, names=["rul"])["rul"].clip(upper=RUL_CAP).values
    pred = np.clip(model.predict(last[feature_cols()]), 0, RUL_CAP)
    rmse = float(np.sqrt(mean_squared_error(true_rul, pred)))
    mae = float(np.mean(np.abs(true_rul - pred)))

    bundle = {
        "model": model,
        "rmse": rmse,
        "mae": mae,
        "eval": pd.DataFrame({"unit": last["unit"].values, "true_rul": true_rul, "pred_rul": pred}),
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    manifest = {"schema_version": 1, "runtime": runtime_versions(), "features": feature_cols(),
                "window": WINDOW, "rul_cap": RUL_CAP, "dataset_sha256": dataset_hashes(),
                "artifact_sha256": hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest(),
                "metrics": {"rmse": rmse, "mae": mae}, "target": "RUL capped at 125 simulated cycles"}
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return bundle


def load_bundle() -> dict:
    """Load a trusted local artifact only after checking its manifest.

    SHA256 detects accidental changes; it does not authenticate untrusted pickle files.
    Training is always explicit: python -m svf.rul_model.
    """
    if not MODEL_PATH.exists() or not MANIFEST_PATH.exists():
        raise RuntimeError("Model or manifest missing. Run python -m svf.rul_model explicitly to train.")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    expected = {"schema_version": 1, "runtime": runtime_versions(), "features": feature_cols(),
                "window": WINDOW, "rul_cap": RUL_CAP, "dataset_sha256": dataset_hashes(),
                "artifact_sha256": hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()}
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise RuntimeError(f"Model {key} mismatch. Install requirements.lock.txt or retrain explicitly.")
    return joblib.load(MODEL_PATH)


def predict_test_units(bundle: dict) -> pd.DataFrame:
    """Predicted RUL (sim cycles) at the latest cycle of every test unit, plus its sensor history."""
    te = add_features(load("test"))
    last = te.groupby("unit").tail(1).copy()
    last["pred_rul"] = np.clip(bundle["model"].predict(last[feature_cols()]), 0, RUL_CAP)
    return last[["unit", "cycle", "pred_rul"]].reset_index(drop=True)


if __name__ == "__main__":
    b = train()
    print(f"Test RMSE: {b['rmse']:.2f} cycles | MAE: {b['mae']:.2f} cycles")
