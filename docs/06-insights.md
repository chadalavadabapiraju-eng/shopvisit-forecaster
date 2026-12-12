# Spend, structure risk and prediction log

> All inputs are **synthetic and fictional** (`svf/history.py`). Nothing here is validated
> against real invoices, log cards or outcomes. To use real data, replace the builders in
> `svf/history.py`; the column layouts are documented on each function.

## 1. Next year vs last year, by customer (`svf/savings.py`)

- Last year's actual spend per customer comes from the visit ledger. A 20-engine fleet has
  few visits a year, so a customer with none last year is compared with its 3-year average
  (the `reference_basis` column says which). With no history at all, no percentage is shown.
- Next-year spend is the forecast engine's cost midpoint for each engine's **next** visit
  inside the 12-month window. Repeat visits are not forecast.
- Each lever changes one planning assumption and re-runs the full forecast: lower EGT
  floor, lower LLP build goal, smaller LLP stub buffer, and all three together.
- `effect` separates real savings (36-month cost falls) from **timing only** (a visit slips
  out of the 12-month window; spend is deferred, not removed) and **costs more**.
- Every lever carries a stated risk. They are options to review, not recommendations.

## 2. Damage-prone structure positions (`svf/damage.py`)

Inputs: induction log cards joined to the part master (10 structural positions).

- Finding rate per position with an 80% Wilson interval, and a shrunk rate that pulls
  small samples toward the fleet average.
- **High**: at least the minimum inductions and the interval's lower bound at or above the
  threshold (default 25%). **Watch**: the shrunk rate reaches the threshold but evidence is thin.
- Cycle ratio: finding rate at high vs low cycles-since-new.
- For each upcoming visit and flagged position: P(finding), P(repair or replace),
  expected extra labour hours, an evidence label (High/Medium/Low) and a rule-based
  suggestion (for example, stage a repair kit, or add an earlier interim inspection).
- A backtest learns on older inductions and scores the latest three years against a
  fleet-average baseline. The sample is small; treat it as indicative.

Limits: only inspected positions can show findings, so rates are biased toward what gets
looked at; flags show correlation, not root cause.

## 3. How AI is used and how confident it is

The numbers come from Python (the forecast engine and the rate model above). Claude only
explains results in the optional copilot; it does not produce predictions. Confidence is
shown as an interval or probability plus a sample-size label. The shop-visit windows are
scenario ranges, not calibrated intervals.

## 4. Prediction log (`svf/predlog.py`)

SQLite file `var/prediction_log.sqlite` (not committed). `predictions` is append-only
(database triggers block updates and deletes); `outcomes` records what happened.

- Shop-visit date: correct if the actual induction falls inside the predicted window;
  error in days from the predicted date.
- Structure finding: correct if (probability >= 0.5) matches the finding; Brier score.
- Reports: hit rate, mean date error, calibration table, largest deviations.
- **Simulate outcomes** fabricates results for the demo and tags them `simulated`. They
  show how the log works, not how accurate the model is.
