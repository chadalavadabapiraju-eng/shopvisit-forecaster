"""Development evaluation on many simulated fleets with long follow-up ("oracle" outcomes).

For each seed a fleet is simulated for 9 years. Predictions are made at the start of Year 3 and
Year 4 from earlier data only, and scored against the first real removal after the checkpoint,
which is known for almost every engine (no censoring problem). Reports, per version, the mean
absolute date error, bias, window coverage and the Brier score of "removed within 12 months".

These sets are for DEVELOPMENT. The sealed holdout is scored separately, once.
Usage: python scripts/multiseed_eval.py [n_seeds] [first_seed]
"""
import sys

import numpy as np
import pandas as pd

from svf import fiveyear as F
from svf import walkforward as W

VERS = ("layer1", "layer2", "survival", "survival_cal")


def one_seed(seed: int, years: int = 9) -> pd.DataFrame:
    data = F.build_five_year_data(seed=seed, years=years)
    rows = []
    for y in (3, 4):
        t = F.year_start(y)
        preds, _ = W.predict_checkpoint(data, y)
        p = preds[preds["version"].isin(VERS)]
        nxt = data["Visits"][data["Visits"]["visit_date"] >= t].groupby("esn")["visit_date"].min().rename("actual")
        p = p.merge(nxt, left_on="esn", right_index=True, how="left")
        horizon_end = F.year_start(years + 1)
        p = p[p["actual"].notna()]  # follow-up is 5-6 years, so this drops almost nobody
        p["dev"] = (p["actual"] - p["predicted"]).dt.days
        p["hit"] = (p["actual"] >= p["window_early"]) & (p["actual"] <= p["window_late"])
        p["within12"] = (p["actual"] < t + pd.DateOffset(years=1)).astype(float)
        pr = p["p_remove_12m"].fillna((p["predicted"] < t + pd.DateOffset(years=1)).astype(float))
        p["brier"] = (pr - p["within12"]) ** 2
        g = p.groupby("version").agg(n=("dev", "size"), mae=("dev", lambda x: x.abs().mean()), bias=("dev", "mean"),
                                     coverage=("hit", "mean"), brier=("brier", "mean"))
        g["seed"], g["checkpoint"] = seed, y
        rows.append(g.reset_index())
    return pd.concat(rows)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    first = int(sys.argv[2]) if len(sys.argv) > 2 else 101
    res = pd.concat([one_seed(s) for s in range(first, first + n)])
    res.to_csv("reports/multiseed_dev.csv", index=False)
    summ = res.groupby(["checkpoint", "version"]).agg(mae=("mae", "mean"), mae_sd=("mae", "std"), bias=("bias", "mean"),
                                                      coverage=("coverage", "mean"), brier=("brier", "mean")).round(3)
    print(summ.to_string())
    piv = res.pivot_table(index=["seed", "checkpoint"], columns="version", values="mae")
    for a, b in (("survival", "layer2"), ("survival", "layer1"), ("layer2", "layer1")):
        d = (piv[a] - piv[b])
        print(f"{a} minus {b}: mean MAE diff {d.mean():.1f} days, better in {int((d < 0).sum())} of {len(d)} seed-checkpoints")
