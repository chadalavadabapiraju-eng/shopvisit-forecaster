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

Prediction identity includes the scenario and full date/window/probability payload.
Changed windows or probabilities are retained even when the point date is unchanged.
Existing logs migrate atomically, preserving IDs and outcomes; legacy full inputs cannot
be recovered. Corrections append timestamped, immutable `outcome_history` revisions and
update the current outcome in one transaction. The tab exposes scenario manifests and
revision history. Summaries and calibration separate scenarios and outcome sources.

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

Stress logs persist the full analysis identity (baseline, engine ratings and module
multipliers) and synthetic truth for both layers. Simulation uses each stored scenario's
truth after reopening the app; current widget or chat state cannot reassign it. Fabricated
events are reused across model versions of the same scenario. Logged baseline finding
controls also receive their own analysis identity. This is demo scoring, not independent
operational accuracy evidence.

## 6. Walk-forward test on a frozen five-year history (`svf/fiveyear.py`, `svf/walkforward.py`)

**Frozen data.** `data/five_year_history.xlsx` holds 80 fictional engines over five calendar
years (2021-2025 = Year 1-5): Engines, EngineYears (stress rating and cycles per year) and
Visits (about 23 removals a year, 118 in total). It was generated once from a fixed seed and
is **read-only**: sheets are protected, its SHA-256 sits in `five_year_history.sha256` and in
the README sheet, and `load_frozen` refuses a file whose content differs. `write_frozen`
refuses to overwrite it. The hidden generator truth is not stored in the file.

**The test.** At the start of Year 3 every engine gets a predicted next-removal date from
Years 1-2 only; at the start of Year 4 from Years 1-3; at the start of Year 5 from Years 1-4.
After each year the predictions are scored against the removals that really happened
(deviation in days, hit rate on the predicted window, recall, false alarms) and the model is
refitted with the new year for the next checkpoint. Predictions already made are never
changed: a later checkpoint adds new rows, and `scripts/run_walkforward.py` stops if any
stored prediction would differ from a recomputation.

Three versions: `layer1` (historical average), `layer2_static` (the stress model fitted at
Year 3 and never updated), `layer2` (refitted every year, windows widened to the observed
error spread). Comparing the last two shows whether yearly correction helps.

**What happened (this synthetic data).** The learned layer beat the historical average in
every year (mean absolute error about 150, 100 and 125 days against 205, 145 and 190), but its
error did **not** fall every year, and refitting did not clearly beat the static model on dates:
with 22-27 removals a year the yearly figures are noisy. What the yearly correction did help
is the prediction **window**: the share of removals landing in the window rose from 0.70 in
Year 3 to 0.96 and 0.91 once windows used the observed spread.

**Why there is no bias shift.** The mean deviation of removals that happened in a year
changes sign depending on whether they are selected by actual or by predicted date, so
shifting dates by it is unreliable and made Year 4 worse in a trial. It is not used.

Outputs: `reports/walkforward_results.xlsx` (Summary, Models, PredictionsScored, README) and
the append-only prediction log. Run it with `python scripts/run_walkforward.py`.

## 7. As-of case files, grain checks and the nested cohort layer (`svf/casefile.py`, `svf/cohort.py`)

This is the coordinator: **code, not a model**. It decides nothing; it assembles, checks and
records.

- **Grain and joins.** Dates are one row per (engine, checkpoint); structure risk is one row
  per (engine, position, checkpoint). `check_grain` fails on missing, null or duplicate keys;
  `safe_merge` fails on key fan-out or any change in row count. The structure grain is declared
  but the frozen workbook has no part-master or log-card sheets, so only the date case file is built from it.
- **As-of.** `asof_view` keeps only visits dated before the checkpoint and earlier years' stress.
  Predictors read only that view. Tests show that corrupting everything after a checkpoint
  leaves the case file byte-identical. The frozen file records the event date only, so the event date stands
  in for the recorded-on date; real data should carry a separate recorded-on column.
- **Case file.** Per engine: features, the candidate dates and windows of each layer side by side
  (never averaged), flags (overdue, stress outside the trained range, no visit recorded, how far
  layers disagree) and provenance. `manifest` hashes the data seen, the code and the case file.
  Outcomes (`sealed_outcomes`) live apart and are held by the scorer only.
- **Cohort layer.** Candidate columns are fixed in advance: customer, utilisation band, previous
  workscope, and customer x utilisation. At each checkpoint the last recorded year is held out:
  cohort adjustments learned on the older data are applied to it, and a definition is kept only if
  it lowers the error by at least 5%. A cohort is used only with at least 15 cases, otherwise the
  prediction falls back to its coarser level and then to the fleet; adjustments are shrunk toward zero.
  The level used is reported on every row. The version is `layer2_cohort`.

**Result on the frozen history:** no cohort definition earned a place in any year (best gains
0.0%, 0.2% and 1.9%), so `layer2_cohort` equals `layer2` there. That is the correct answer, because
the generator has no cohort effect. A test plants a Customer A effect (intervals 30% shorter): the
layer then selects it, moves Customer A dates earlier and the others later.

**Nothing already predicted changed.** A test hashes every Year 3-5 date from `layer1`,
`layer2_static` and `layer2` and requires the value recorded before this layer existed.
One defect was fixed on the way: for engines already past their expected life, a window could end
before its own point date. Windows now always contain the date (4 of the first 720 rows; the one visible effect is layer2_static's Year 4 window hit rate, 0.83 to 0.87);
no date changed.

The subsequent judging session uses these case files and manifests. Its completed
experiment and decision not to adopt the judge are described in section 8 below.

## 8. The judge session (`svf/judge.py`, `scripts/score_judge.py`)

**How it ran.** For each checkpoint year the code wrote a packet from the as-of case file
(candidate dates and windows of every layer, flags, cohort information and the track record of
earlier years; no outcomes, no later data) plus a brief and the packet's hash. A fresh session
per year (Years 3, 4 and 5, run separately and not forked from this conversation) read only that
folder and wrote one decision per engine: a candidate, a confidence, a flag and a reason. It could
not write a date of its own. Code then validated every file strictly (all engines exactly once,
legal values, packet hash echoed back), took the chosen candidate's date and window, and scored
it against two fixed rules chosen beforehand: always `layer2`, and the median of the candidate
dates. The packets, the decisions and the verdict are in `reports/judge/`; tests regenerate the
packets and re-derive the verdict from the decisions.

**Pre-declared test.** Keep the judge only if, against each fixed rule, it has the lower error in
at least two of the three years and a paired bootstrap 90% interval of the pooled difference
lies wholly below zero.

**Result: not adopted.** Mean absolute error (days) of judge / always-layer2 / median:
Year 3 139 / 148 / 148; Year 4 102 / 99 / 101; Year 5 125 / 124 / 125. Pooled over 72 removals the
judge was 2.4 days better than always-layer2 (90% interval -11.2 to +6.0) and 3.1 days better than
the median rule (-11.8 to +5.1): indistinguishable from zero. Its stated confidence did not track
its error: the share of removals within 90 days was 0.43 for "high", 0.41 for "medium" and 0.39
for "low". The judge mostly chose `layer2` (172 of 240), with `layer2_static` 51 times
and `layer1` 17 times.

**Caveats.** The median rule's window hit rate (0.96-1.0) is not comparable: its window is the
union of three candidate windows and is much wider. Blindness was instructed and tied to the packet
hash but cannot be enforced by code; each session reported reading only its folder, which cannot be
verified. With 22-27 removals a year only a large improvement could have passed this test.

## 9. Survival model and the sealed holdout

`svf/survival.py` adds a censoring-aware model (log-normal accelerated failure time; a Weibull
version is also implemented). Unlike the stress model, it uses engines still flying: their
current interval is a censored observation. It gives a median remaining life with no arbitrary
overdue floor, a probability of removal within 12 months, and windows rescaled by cross-fitting.

**Development evidence** (20 simulated fleets, seeds 111-130, 9 years of follow-up so nearly
every outcome is known; `reports/multiseed_dev_summary.txt`): date error is about the same as
the stress model (survival minus layer 2: -2.2 days, better in 24 of 40 cases, so no real
difference), bias is near zero where layer 2 runs 36-40 days late, and the 12-month Brier score
is lower (0.081-0.092 vs 0.124-0.127). The family (log-normal over Weibull) was chosen on seeds
101-110 before these runs.

**Sealed holdout** (`data/sealed_holdout.xlsx`, seed 777, generated after the code was committed
and scored once; rules were written before the file existed; `reports/sealed_result.json`):

| Version | MAE days | Window coverage | Brier (12 months) |
|---|---|---|---|
| layer1 | 160.9 | 0.78 | 0.200 |
| layer2_static | 116.1 | 0.71 | 0.112 |
| layer2 | 122.3 | 0.81 | 0.104 |
| layer2_cohort | 121.4 | 0.82 | 0.096 |
| survival | 132.7 | 0.70 | 0.084 |
| survival_cal | 132.7 | 0.71 | 0.084 |

All three pre-declared checks passed (Brier below layer 2; calibrated coverage in 65-95%; date
error within 1.10 x layer 2). Read this narrowly: the survival model is better at *probability*
of removal within a year, and its dates are slightly worse than layer 2's (about 8% higher MAE),
not better. Calibrated windows moved coverage only from 0.70 to 0.71, well short of the nominal
80%. The sealed set is one fleet of 80 engines from the same simulator, so it checks for
overfitting to the development seeds but not for a different real-world process. The sealed
file is spent: a second scoring needs `--burn` and is logged.
