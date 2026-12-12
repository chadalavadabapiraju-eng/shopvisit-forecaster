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

## 5. Two layers: computation first, learned stress layer on top (`svf/stress.py`)

**Layer 1: deterministic.** The EGT / LLP / health arithmetic in `svf/forecast.py`, plus a
plain historical-average benchmark (`historical_average_table`): remove when cycles since
the last visit reach the fleet's mean past interval. Same inputs, same dates, no learning.

**Layer 2: learned.** Each aircraft has a **stress rating** (1.0 = fleet-typical; hotter or
dustier operation, higher derate and shorter sectors push it up). The recorded history gives:

- **Interval model:** `log(interval) = a + b * log(stress)`, fitted by least squares on
  complete past intervals. Wear-driven cycles (EGT margin, health) are multiplied by
  `(new rating / engine baseline) ** b`. **LLP life is a cycle count and never moves**, so
  stress can bring a wear-driven removal ahead of an LLP one but cannot delay an LLP one.
  The window uses the model's residual spread (80%), and the induction date plus the shop
  turnaround gives the **out-of-service and back-in-service** dates.
- **Structure model:** a logistic regression on position, log stress and cycles since new,
  with bootstrap 80% ranges. Per engine it ranks positions by expected extra hours and flags
  those to inspect **before** the planned induction (probability >= 35% or a rise of
  >= 10 points over baseline), with an "inspect by" date (90 days before induction when
  p >= 0.5, otherwise 45, never earlier than the planning date). Component stress can be
  set per module (for example HPT 1.2) to test hotter sections.

**Confidence and limits.**
- The evidence label (High/Medium/Low) comes from sample size and fit; ratings outside the
  range seen in history are flagged because the model is extrapolating.
- The synthetic history was generated with an authored stress effect, so recovering it shows
  the code works, not that real engines behave this way. With real data, check the fitted
  sensitivity and its fit before trusting any date.
- Stress is an input you supply or record. The model does not derive it from flight data.

**Scoring the layers.** In the Prediction log tab, log layer 1 and layer 2 for the same
scenario, then "Simulate outcomes". Both layers are scored against the same fabricated
"reality" (authored truth plus noise), so the layer-2 advantage under high stress is built
in. With real outcomes, record them with `record_visit_outcome` and compare hit rate and
mean date error per model version in the summary.
