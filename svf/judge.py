"""The judge: a fresh session that may only CHOOSE among candidate dates.

Flow (one run per checkpoint year, each in its own fresh session):

1. Code writes a *packet file* from the as-of case file: per engine the candidate dates of
   every layer, flags, the track record of earlier years and the rules. No outcomes, no
   later years, no workbook.
2. The judge session reads only that file and writes a *decisions file*: per engine one
   candidate, a confidence, an optional flag and a short reason. It cannot invent a date.
3. Code validates the decisions strictly (every engine exactly once, legal values, packet
   hash echoed back), turns them into dated predictions and scores them against two FIXED
   rules chosen in advance: ``rule_layer2`` (always the refitted stress model) and
   ``rule_median`` (median of the candidate dates).
4. A pre-declared verdict decides whether the judge is kept (see ``verdict``). The default
   answer is "not adopted".

Limits: a session cannot be sealed off by code alone. The packet folder holds nothing but
the packets and the brief, and the decisions are tied to the packet hash, but a judge with
file tools could in principle look elsewhere. Treat the judge's blindness as instructed and
checkable by its reasons, not as enforced.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import casefile, walkforward
from .fiveyear import N_YEARS, asof_view, year_start

CANDIDATES = {"layer1": "layer1", "layer2_static": "static", "layer2": "layer2", "layer2_cohort": "cohort"}
CONFIDENCE = ("low", "medium", "high")
FLAGS = ("none", "overdue", "stress_out_of_range", "layers_disagree", "thin_history", "other")
RULES = ("rule_layer2", "rule_median")
# Pre-declared acceptance test (see ``verdict``)
MIN_YEARS_WON = 2
BOOT_N, BOOT_SEED = 4000, 0


def _d(x) -> str:
    return pd.Timestamp(x).strftime("%Y-%m-%d")


def track_record(res: dict[str, pd.DataFrame], year_index: int) -> list[dict]:
    """What earlier checkpoints scored, limited to facts known on the checkpoint date.

    Only removals that happened inside an earlier year are used. ``false_alarms`` is excluded
    on purpose: it looks at removals after that year and would leak the future.
    """
    s = res["summary"]
    s = s[(s["year"] < year_index) & s["version"].isin(CANDIDATES)][["year", "version", "removals_in_year", "mae_days", "median_abs_days",
                                   "bias_days", "window_hit_rate"]]
    return json.loads(s.to_json(orient="records"))


def build_packet(case: pd.DataFrame, manifest: dict, year_index: int, track: list[dict]) -> dict:
    engines = []
    for r in case.itertuples():
        cand = {v: {"date": _d(getattr(r, f"{s}_date")), "early": _d(getattr(r, f"{s}_early")),
                    "late": _d(getattr(r, f"{s}_late"))} for v, s in CANDIDATES.items()}
        engines.append({"esn": r.esn, "customer": r.customer, "cycles_per_month": r.cycles_per_month,
                        "stress_now": round(float(r.stress_now), 3), "cycles_since_last_visit": int(r.cslsv),
                        "last_visit": _d(r.last_visit), "candidates": cand, "cohort_level": r.cohort_level,
                        "cohort_n": int(r.cohort_n),
                        "flags": {"overdue": bool(r.flag_overdue), "stress_out_of_range": bool(r.flag_stress_out_of_range),
                                  "no_visit_recorded": bool(r.flag_no_visit_recorded),
                                  "layer1_vs_layer2_days_apart": int(r.flag_layers_disagree_days)}})
    return {"checkpoint": str(year_start(year_index).date()), "year_index": year_index,
            "candidate_names": list(CANDIDATES), "confidence_values": list(CONFIDENCE), "flag_values": list(FLAGS),
            "track_record_of_earlier_years": track, "manifest": manifest, "engines": engines}


def packet_hash(packet: dict) -> str:
    return hashlib.sha256(json.dumps(packet, sort_keys=True).encode()).hexdigest()


BRIEF = """# Judge brief

You are the judge for one checkpoint. Read ONLY `{packet}` in this folder. Do not open any
other file or folder on this machine, do not search for outcomes, and do not use knowledge of
what really happened. If you cannot work from the packet alone, say so in your final message.

For each engine in `engines`, choose exactly ONE of the candidate dates in its `candidates`
(`layer1` = plain historical average; `layer2_static` = stress model fitted once at Year 3;
`layer2` = stress model refitted every year; `layer2_cohort` = layer2 plus a cohort
adjustment, equal to layer2 when no cohort was justified). You may not write a date of your
own. Use the flags, how far the candidates disagree, the cohort information and the
`track_record_of_earlier_years` (how each candidate scored in earlier years; empty in the
first checkpoint).

Write `{decisions}` as JSON:

{{"packet_sha256": "<copy the value from {sha_file}>",
  "decisions": [{{"esn": "...", "choice": one of {choices},
                  "confidence": one of {confidences}, "flag": one of {flags},
                  "reason": "1-240 characters"}}, ...]}}

Rules: one entry per engine, no extras, no repeats, every field required. Confidence is your
honest belief that the chosen date is within 90 days of the real removal. Keep reasons
specific (name the flag, disagreement or track-record fact you used). Do not default to the
same choice for everyone unless the evidence really supports it.
"""


def write_session_folder(folder: Path, packet: dict, year_index: int) -> dict:
    """Create the folder a fresh judge session works in: packet, its hash and the brief only."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    name = f"packet_year{year_index}.json"
    digest = packet_hash(packet)
    (folder / name).write_text(json.dumps(packet, indent=1), encoding="utf-8")
    (folder / "packet_sha256.txt").write_text(digest + "\n", encoding="utf-8")
    (folder / "BRIEF.md").write_text(BRIEF.format(
        packet=name, decisions=f"decisions_year{year_index}.json", sha_file="packet_sha256.txt",
        choices=json.dumps(list(CANDIDATES)), confidences=json.dumps(list(CONFIDENCE)), flags=json.dumps(list(FLAGS))),
        encoding="utf-8")
    return {"packet": name, "sha256": digest, "decisions": f"decisions_year{year_index}.json"}


def validate_decisions(raw: dict, packet: dict) -> pd.DataFrame:
    """Strict check. Returns a frame (esn, choice, confidence, flag, reason) or raises ValueError."""
    if raw.get("packet_sha256") != packet_hash(packet):
        raise ValueError("Decisions do not carry the hash of the packet they were made from")
    dec = raw.get("decisions")
    if not isinstance(dec, list):
        raise ValueError("decisions must be a list")
    want = [e["esn"] for e in packet["engines"]]
    got = [d.get("esn") for d in dec]
    if len(got) != len(set(got)):
        raise ValueError("An engine appears more than once")
    if set(got) != set(want):
        raise ValueError(f"Engines missing: {sorted(set(want) - set(got))[:3]}; unknown: {sorted(set(got) - set(want))[:3]}")
    for d in dec:
        if set(d) != {"esn", "choice", "confidence", "flag", "reason"}:
            raise ValueError(f"{d.get('esn')}: fields must be exactly esn, choice, confidence, flag, reason")
        if d["choice"] not in CANDIDATES:
            raise ValueError(f"{d['esn']}: choice {d['choice']!r} is not a candidate")
        if d["confidence"] not in CONFIDENCE or d["flag"] not in FLAGS:
            raise ValueError(f"{d['esn']}: illegal confidence or flag")
        if not isinstance(d["reason"], str) or not 1 <= len(d["reason"].strip()) <= 240:
            raise ValueError(f"{d['esn']}: reason must be 1-240 characters")
    return pd.DataFrame(dec)


def fixed_rules(case: pd.DataFrame) -> pd.DataFrame:
    """The two pre-declared fixed rules as prediction rows (esn, version, predicted, window)."""
    rows = []
    for r in case.itertuples():
        dates = [r.layer1_date, r.static_date, r.layer2_date] + ([r.cohort_date] if r.cohort_name != "none" else [])
        med = pd.Series(pd.to_datetime(dates)).median().normalize()
        rows.append({"esn": r.esn, "version": "rule_layer2", "predicted": r.layer2_date,
                     "window_early": r.layer2_early, "window_late": r.layer2_late})
        rows.append({"esn": r.esn, "version": "rule_median", "predicted": med,
                     "window_early": min(r.layer1_early, r.layer2_early, r.static_early),
                     "window_late": max(r.layer1_late, r.layer2_late, r.static_late)})
    return pd.DataFrame(rows)


def judged(case: pd.DataFrame, decisions: pd.DataFrame) -> pd.DataFrame:
    """Prediction rows for the judge: the chosen candidate's date and window."""
    c = case.set_index("esn")
    rows = []
    for d in decisions.itertuples():
        s = CANDIDATES[d.choice]
        rows.append({"esn": d.esn, "version": "judge", "predicted": c.loc[d.esn, f"{s}_date"],
                     "window_early": c.loc[d.esn, f"{s}_early"], "window_late": c.loc[d.esn, f"{s}_late"],
                     "choice": d.choice, "confidence": d.confidence, "flag": d.flag})
    return pd.DataFrame(rows)


def score_year(case: pd.DataFrame, decisions: pd.DataFrame, data: dict[str, pd.DataFrame], year_index: int) -> pd.DataFrame:
    """Judge and fixed rules scored against what happened (first removal on/after the checkpoint)."""
    preds = pd.concat([judged(case, decisions), fixed_rules(case)], ignore_index=True)
    preds["plan_date"] = year_start(year_index)
    preds["overdue"] = False
    return walkforward.score(preds, data["Visits"], year_index)


def verdict(scored: dict[int, pd.DataFrame]) -> dict:
    """Pre-declared adoption test.

    The judge is adopted only if, against EACH fixed rule, it has a lower mean absolute error in
    at least ``MIN_YEARS_WON`` of the years AND a paired bootstrap 90% interval of the pooled
    difference in absolute error lies entirely below zero.
    """
    out = {"adopt": True, "vs": {}}
    pooled = pd.concat([s[s["in_year"]].assign(year=y) for y, s in scored.items()])
    for rule in RULES:
        wins, per_year = 0, {}
        for y, s in scored.items():
            g = s[s["in_year"]].pivot(index="esn", columns="version", values="deviation_days").abs()
            j, r = g["judge"].mean(), g[rule].mean()
            per_year[y] = {"judge_mae": round(float(j), 1), f"{rule}_mae": round(float(r), 1)}
            wins += int(j < r)
        p = pooled.pivot_table(index=["year", "esn"], columns="version", values="deviation_days").abs()
        diff = (p["judge"] - p[rule]).to_numpy()
        rng = np.random.default_rng(BOOT_SEED)
        means = np.array([rng.choice(diff, len(diff)).mean() for _ in range(BOOT_N)])
        lo, hi = np.quantile(means, [0.05, 0.95])
        ok = wins >= MIN_YEARS_WON and hi < 0
        out["vs"][rule] = {"years_won": wins, "mean_abs_diff_days": round(float(diff.mean()), 1),
                           "ci90": [round(float(lo), 1), round(float(hi), 1)], "per_year": per_year, "passes": bool(ok)}
        out["adopt"] = out["adopt"] and ok
    out["n_removals"] = int(len(pooled.drop_duplicates(["year", "esn"])))
    return out


def by_confidence(scored: dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Does the judge's stated confidence track its error? (mean abs days and share within 90 days)."""
    s = pd.concat([x[(x["version"] == "judge") & x["in_year"]] for x in scored.values()])
    s = s.assign(abs_dev=s["deviation_days"].abs())
    return (s.groupby("confidence").agg(n=("abs_dev", "size"), mae_days=("abs_dev", "mean"),
                                        within_90=("abs_dev", lambda x: float((x <= 90).mean()))).round(3).reset_index())


def prepare_year(data: dict[str, pd.DataFrame], res: dict[str, pd.DataFrame], year_index: int):
    """As-of case file, manifest, packet and the sealed-off track record for one checkpoint."""
    view = asof_view(data, year_index)
    emp = walkforward.spread_from([res["scored"][res["scored"]["plan_date"] < year_start(year_index)]])
    static = walkforward.predict_checkpoint(asof_view(data, walkforward.FIRST_CHECKPOINT), walkforward.FIRST_CHECKPOINT)[1]         if year_index > walkforward.FIRST_CHECKPOINT else None
    case = casefile.build_case_files(view, year_index, emp, static)
    mani = casefile.manifest(view, case, year_index)
    return case, build_packet(case, mani, year_index, track_record(res, year_index))
