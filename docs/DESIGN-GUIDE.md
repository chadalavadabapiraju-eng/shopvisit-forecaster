# Shop Visit Forecaster: design and user guide

Updated with contract-aware engine support, 13 December 2026, on top of the prediction-audit fixes. All examples use fictional data. This guide and the refreshed English video cover the current eleven-tab application, including pooling permission, lease-return corrections, reservation confirmation and reopening the saved plan.

## 1. What the application does

An engine shop visit means removing an aircraft engine for maintenance. The demo helps a planner explore when the next removal might occur, its likely workscope, an illustrative cost range, and whether spare engines cover overlapping shop visits. It is a portfolio project, not an approved maintenance or airworthiness system.

The simplest flow is: set assumptions, review the fleet, investigate an engine, compare scenarios, and export the plan. The research tabs then show how a team could learn from historical visits and track predictions against later outcomes.

## 2. Try the application in order

1. Install the pinned dependencies in a virtual environment and run `python -m streamlit run app.py`. See `SETUP-windows.md` for the Windows commands. An API key is unnecessary for the forecasting and research tabs.
2. Set the planning date and utilisation in the sidebar. EGT floor is the minimum exhaust gas temperature margin; LLP means a life-limited part. The LLP buffer removes an engine before the illustrative limit. Build goal controls which parts would have insufficient remaining life after the next visit.
3. Read Fleet plan, then Calendar. The aggregate warning compares shop occupancy with the sidebar's assumed interchangeable spare count. Open Engine support for named-engine eligibility, agreements and reservations; that register is separate from the aggregate count.
4. Open Engine detail. Inspect the removal driver, EGT projection and individual LLP replacement flags. The earliest applicable removal constraint determines the baseline date.
5. Open Spend vs last year and Structure risk. Read the risk and evidence columns alongside the headline numbers. A cost moving outside twelve months is a deferral, not necessarily a saving.
6. In Stress scenarios, increase the fleet stress multiplier from 1.0 to 1.2. Compare layer 1 and layer 2 dates. A life limit still caps the result. Export the stress CSV if needed.
7. Log layer 1 and layer 2 predictions, then open Prediction log. Simulate outcomes only to demonstrate the mechanism: these outcomes are fabricated and explicitly tagged simulated.
8. Open Walk-forward test. Compare versions and checkpoint years. Earlier years train the model; later outcomes score the already made prediction. Read the recorded judge verdict below the results.
9. Optionally configure an Anthropic key privately and ask Copilot a fleet-planning question. The video shows the key-required state because no live key was used. Do not paste keys into screenshots, Git or public demos.
10. Download the plan CSV. Export scenario assumptions separately to reproduce the baseline assumptions. The exported assumptions do not yet capture all analysis-tab controls; see the limitations below.

## 3. Every tab and its purpose

Fleet plan shows the twenty-engine baseline plan: next visit, early/late range, removal driver, workscope and illustrative costs. It also provides CSV export. Dates and budget counts are calculated in Python.

Calendar plots the removal windows, annual cost bands and engines in the shop against spares. Coverage extends through the last next-visit turnaround. It counts overlapping next visits; it does not optimize shop slots or forecast repeat visits.

Engine support checks named replacement engines against ownership, pooling consent, configuration eligibility, lease commitments and existing reservations. It supports either a specified engine serial number or any eligible replacement. Proposed allocations require explicit local confirmation before becoming saved reservations. Gaps include a reason per engine; specific-engine requirements include a latest lease-return deadline.

Engine detail explains one engine through its three competing removal constraints, EGT trend, LLP remaining-life chart and synthetic health curves. It is the place to trace a fleet number back to its inputs.

Spend vs last year groups historical and projected spend by fictional customer. If a customer had no visits last year, the reference can use its three-year average. EGT floor, build goal and buffer levers rerun the forecast. The effect column separates reduced 36-month modeled cost, timing shifts and increased cost. These are illustrative trade-offs, not operational recommendations.

Structure risk ranks ten structural positions using synthetic inspection log cards. It reports finding rates, 80% Wilson intervals, sample-size evidence and expected extra work at an upcoming induction. A held-out three-year comparison checks the mechanism. Inspection selection can bias rates, and correlation does not establish a cause.

Stress scenarios fits a historical relationship between stress and on-wing interval, plus a logistic structure-finding model. Fleet, aircraft and module controls explore changes. The result includes layer 1 versus layer 2 dates, return-to-service dates, extrapolation flags and inspection priorities. Module controls affect structure risk only. Stress is supplied as an assumption, not inferred from flight telemetry.

Walk-forward test reads the frozen five-year workbook: eighty fictional engines, 2021–2025. At the starts of Years 3, 4 and 5, models use only earlier records. Historical average, static stress, refitted stress, cohort and survival variants are compared. The tab also displays the recorded candidate-selection judge verdict. This is a separate research dataset from the twenty-engine fleet.

Prediction log stores predictions in a local SQLite database. Database triggers block updating and deleting prediction rows. Identity includes scenario inputs and the complete prediction payload, so revised windows and probabilities remain distinct. Later outcomes are recorded separately; corrections append an immutable revision before updating the current-outcome view. Reports distinguish scenarios and recorded versus simulated sources. Expand Scenario inputs and outcome revision history to inspect provenance.

Copilot streams optional Claude explanations of the current baseline forecast. It receives grounded forecast context, LLP tables, scenario assumptions, budgets and spare gaps. It does not calculate the forecast or automatically explain every research scenario. A scenario change clears baseline chat so old answers are not reused against new assumptions.

Model & method explains the health source. Public mode uses authored fixtures and mathematical sensor curves. Optional local NASA research mode is separate and requires user-acquired data and locally trained artifacts. The synthetic-history learned models are explained in this guide and `06-insights.md`.

## 4. Data and software architecture

The main path is: fixed-seed synthetic builders → shared snapshot service → deterministic forecast → Streamlit, read-only MCP tools and copilot context. The shared service helps these baseline interfaces use the same assumptions and numbers.

`svf/fleet.py` builds twenty engines, eleven LLPs per engine and twenty-four EGT observations per engine. `svf/health.py` supplies the public health fixtures. `svf/service.py` creates the scenario snapshot. `svf/forecast.py` validates assumptions, evaluates constraints, computes costs and calculates spare coverage.

`svf/history.py` builds synthetic visit records, structural part definitions and inspection log cards. `savings.py`, `damage.py` and `stress.py` consume those records. `predlog.py` stores predictions and outcomes locally. `fiveyear.py`, `casefile.py`, `cohort.py`, `walkforward.py`, `survival.py` and `judge.py` support the frozen-data research workflow.

`svf/support.py` adds a deterministic allocation layer consuming the baseline forecast and five record tables: assets, owner agreements, customer support contracts, leases and reservations. It does not change removal predictions. It uses the demo fleet's fictional customer mapping and entered configuration labels; it does not infer installation eligibility from engine names. The copilot and MCP tools continue to explain the baseline aggregate plan and do not yet query the named support register.

The MCP server exposes six read-only tools: fleet summary, engine list, engine forecast, LLP status, engines due in a date range and spare shortfalls. It does not authorize maintenance actions or write shop plans. A successful transport test establishes tool connectivity, not a successful human-operated Claude Desktop demonstration.

Streamlit caches expensive fits and frozen-data computations. The SQLite log is local mutable state, excluded from Git. Public deployments would need a deliberate persistence, access-control and session-isolation design. Current architecture is suitable for a local portfolio demo.

## 4a. Plan customer engine support

Start in Engine support. Expand the five record editors to inspect or change engine ownership, verification and serviceability, approved configuration labels, owner agreement permissions and customer allowlists, customer support obligations, scheduled lease returns and confirmed reservations. Use semicolons between allowed customers or configuration labels. Dates are calendar dates; agreement and support-contract expiry dates are inclusive.

Pooling permission is allowed, prohibited or unverified. For use by someone other than the verified owner, the engine requires a matching-owner agreement, explicit allowed permission, an eligible customer and validity covering the entire reserved period. Missing consent is blocked. The verified owner may use its own engine without onward-pooling consent, but the customer support contract, configuration, serviceability and scheduling checks still apply.

A customer support contract is attached to one installed engine's next visit. Eligible means any registered engine meeting the required configuration and commercial checks; specific means only the named replacement ESN. The demo seeds twenty support contracts and eight pool engines. POOL-001 has a specific-engine obligation and an intentionally late scheduled lease return, demonstrating an owner coverage gap. Other examples show prohibited pooling, unverified consent, unverified ownership and nonserviceability.

The preparation input combines return inspection, transport and installation preparation. Latest return equals the earliest predicted removal minus preparation days. Reservation occupancy runs from that preparation start through the latest removal plus the sidebar shop turnaround and the recovery buffer. With no turnaround or recovery and a point-date window, at least one installation day is protected. Occupancy intervals are half-open: an engine released on an end date can begin another reservation that day. A missed preparation deadline is a gap, not a claim of immediate readiness.

The planner verifies existing commitments, then protects specific-engine requests before general requests. Within that order it sorts by preparation start and request ID, preferring owner engines and then ESN. It rejects overlapping active leases, confirmed reservations and newly proposed allocations. A cancelled lease or reservation releases its block. This deterministic first-fit method can leave avoidable gaps; it is not a maximum-utilization optimizer.

To try the example, inspect the specific-engine lease-return table, change LEASE-01's return date to no later than its latest-return deadline, and watch that requirement become proposed if its other checks pass. Review the eligibility table before confirming. Click Confirm proposed engine reservations to save proposals as commitments. Click Save edited engine-support records to persist edits without confirming proposals. To release a commitment, change its status to cancelled and save. A commitment invalidated by revised dates or permissions remains visible as a gap requiring review; the app does not silently substitute or cancel it.

Records are saved locally in var/engine_support.json, excluded from Git. SVF_SUPPORT_FILE can select another local file. Reload reads saved records; reopening the app preserves confirmed reservations. JSON import requires Apply imported support configuration and does not write to disk until Save or Confirm. JSON export contains edited records and already confirmed commitments; proposals are available in the plan CSV and are not secretly confirmed by export. Export support JSON separately from the sidebar's baseline-assumptions JSON.

Saves validate the full schema, use a temporary file and atomic replacement, and reject a stale revision under an exclusive local file lock. This prevents two local writers from silently overwriting each other. A process crash can leave a lock requiring operator review. This remains a local single-user prototype, without authenticated approval roles, a lease execution workflow or an immutable contract-change ledger. No contract is signed, lease issued, engine dispatched or customer notified by these buttons.

The planner trusts entered technical approval, ownership verification, serviceability and contractual return dates. It does not read legal agreements, verify OEM eligibility, project pool-engine LLP consumption, track actual shipping/release milestones or guarantee coverage of an earlier unplanned removal. Preparation/recovery buffers are assumptions. Independent real-data validation and qualified technical/commercial approval remain necessary.

## 5. What AI means in this project

There are three distinct ideas. First, baseline Python rules calculate removal dates, constraints, workscopes and budget bands. Second, statistical models learn patterns from synthetic history. Third, an optional language model explains computed results. They have different evidence and should not be described as one model.

The stress interval model fits log interval against log stress. The structure model estimates finding probabilities from position, stress and engine cycles. Bootstrap ranges describe variation under that synthetic fitting process. The cohort layer tests whether an eligible historical subgroup improves predictions; it falls back when evidence is insufficient.

The survival model uses completed intervals and censored observations: an engine still flying tells us its interval is at least its current age. Log-normal accelerated failure time and Weibull implementations support remaining-life quantiles and twelve-month removal probabilities. The selected research variant uses log-normal survival. It is evaluated in the research workflow, not used to replace the Fleet plan constraint engine.

Claude in the Copilot tab receives a system prompt, the current baseline context and chat. Prompt caching can reuse an unchanged prompt prefix where the provider supports it. Streaming displays partial output; truncation is treated as failure. Public error handling avoids exposing raw provider messages. No measured live AI accuracy, latency improvement or cache saving is established by the mock tests.

A second language-model experiment asked a judge to select an existing candidate forecast, without inventing a new date. It failed its predeclared improvement rule and was not adopted. This recorded research judge is different from the evaluation harness that grades copilot answers.

Claude and Codex were also used during development and review. Assistant-generated changes still need human ownership, regression checks and evidence review. The code and checked-in records establish the implemented behavior; they do not independently verify every claim about what a prior assistant session read.

## 6. The dummy data pack

`demo-data.zip` contains readable CSV exports of the public demo inputs and outputs, the existing frozen development workbook and its checksum, a data dictionary and a manifest. Use the file inventory in the pack to distinguish inputs from calculated outputs.

The fleet snapshot uses planning date 15 November 2026, fleet seed 42, visit-history seed 7 and log-card seed 11. It matches the video's baseline setup. Changing the planning date shifts generated histories and forecast dates. The health values are authored scenarios: feed 32 has RUL 12, feed 76 has RUL 24, and the other feeds have RUL 125 simulated cycles. The spread of 19 is assumed, not measured model error.

The frozen workbook is the existing development artifact, not a newly generated replacement. Its Engines, EngineYears and Visits sheets provide eighty engines, four hundred engine-year records and 118 visits. The hash checked by the loader covers canonical sheet contents; a separate manifest records ordinary file SHA-256 hashes for delivered files.

The refreshed pack also contains engine_support.json for import into Engine support, CSVs for its five record tables and calculated allocation, eligibility and return-deadline outputs. These are authored examples, not actual agreements. The reservation input table starts empty; user-confirmed local records are not exported into the public sample pack.

Individual tests also construct small edge-case inputs in code. The data pack is a reproducible representative fixture and the exact frozen development file; it is not a claim that every test reads one universal input file. The sealed holdout is deliberately omitted from this practice pack. Its existing result is preserved and it must not be repeatedly rescored or tuned against.

## 7. Evidence and honest claims

Fresh engine-support run: 152 tests executed, 148 passed and four optional NASA artifact tests skipped. Twenty tests were added for ownership/consent, contract validity, configuration, lease deadlines, reservation conflicts and persistence, including the Streamlit confirm/reload flow. Eleven earlier regressions cover the prediction-audit fixes. The skipped tests require intentionally unbundled local research files. Test logs are retained locally under `artifacts/review/`.

The post-fix evaluation run passed 200 of 200 mock checks. These check the harness plumbing, not live Claude accuracy or resistance to all prompt attacks. This walkthrough made no paid live copilot calls.

On the previously scored synthetic sealed fleet, layer 2 date MAE was 122.3 days and survival MAE was 132.7 days. Lower is better, so survival dates were worse. Survival's twelve-month Brier score was 0.084 versus 0.104 for layer 2; lower Brier is better, so removal probabilities improved on this simulated fleet. Calibrated window coverage was 71%, below the nominal 80%.

The judge was not adopted because its apparent advantage was not distinguishable from zero under the predeclared test. All these research results come from the same simulator family. They do not establish airline savings, real engine reliability or performance on an independent operational dataset. Sources: `reports/sealed_result.json`, `reports/judge/verdict.json`, `docs/06-insights.md` and the regression logs.

## 8. Review findings and next engineering work

Fixed: prediction identity now includes the complete scenario ID, model, subject, planning date, point date, uncertainty window and probability payload. Exact repeats are ignored; changed windows and finding probabilities are retained. An atomic SQLite migration removes the old uniqueness constraint while preserving prediction IDs and outcome links. Legacy rows retain a clearly labeled legacy scenario identity because their original full inputs cannot be reconstructed.

Fixed: stress scenario identity includes the baseline snapshot, per-engine stress ratings and module multipliers. Both comparison layers use the same immutable persisted manifest and synthetic truth. Simulation retrieves the truth for each logged scenario after a restart and shares each fabricated engine/position event across its model versions. It no longer reads the current session's stress truth. Explicit cross-scenario truth overrides are rejected. Baseline finding controls also have their own analysis identity. These remain scenario-specific fabricated outcomes, not real maintenance events.

Fixed: corrections append timestamped outcome revisions in a database-protected history table. The current outcome is updated in the same transaction, retaining all earlier revisions. Existing databases seed their history from the latest legacy outcome; already overwritten historical revisions cannot be recovered. Migration, reopening, rollback, exact-repeat behavior and separate scenario/source reporting have focused regressions, including a Streamlit flow that logs two stress scenarios and ignores stale session state.

Medium priority: expensive research tabs are eagerly evaluated on ordinary Streamlit reruns. Make research computations lazy or user-triggered, and key caches on the actual input dataset and configuration. This will improve startup time and isolate optional research failures from the basic planning flow.

Medium priority: the installed stack emits a Streamlit warning about the pinned Uvicorn/WebSockets combination behind proxies forwarding non-ASCII headers. Reproduce the hosted deployment path, update to a compatible dependency pair and rerun the app/MCP checks before claiming hosted readiness. The local application rendered successfully in this review.

Documentation priority: older handover and integration reports describe earlier points in time. Read them as historical records. This guide and the updated video explain the merged feature set; neither proves a new hosted deployment or a live copilot test.

## 9. Limitations and release conditions

All fleet values, LLP limits, prices, customer names, costs and stress effects are illustrative. No OEM manual or actual airline history supports them. The baseline date windows are scenario ranges, not calibrated confidence intervals. The conversion from simulated health cycles to flight cycles is an assumption.

The plan covers each engine's next visit. The named-engine support layer enforces entered contract conditions and produces conservative reservations; it does not optimize fleet rotation, shop capacity, contracts, repeated visits, parts inventory or maintenance-program compliance. Stress models learned an effect that the generator deliberately created. Small inspection samples and extrapolation require caution. Cohorts and research probabilities do not replace hard life-limit constraints.

Original code, documentation and authored synthetic fixtures use the repository MIT license. NASA raw files and NASA-trained artifacts are excluded from the public repository; optional local research inputs have separate provenance requirements described in `DATA_PROVENANCE.md`. Fictional branding does not imply endorsement by an airline, NASA or an engine manufacturer.

Ready to describe publicly as a synthetic-data portfolio/research demo, provided these caveats remain visible. Before a production or operational release: validate against independently acquired real records with permission, calibrate ranges, validate live copilot behavior, resolve hosted dependency compatibility, and add authentication, per-user persistence, secrets management and operational monitoring. The local audit fixes do not establish tamper resistance against someone with direct filesystem/database access.

## 10. Resume and LinkedIn wording

Built a Python and Streamlit engine-maintenance planning demo combining EGT trends, LLP constraints, illustrative cost bands and spare-engine coverage for a twenty-engine synthetic fleet.

Implemented synthetic-history stress and survival research with frozen walk-forward evaluation, prediction logging, checksum validation and explicit limits on interpretation.

Integrated an optional grounded Claude copilot and six read-only MCP tools; extended the demo with contract-aware engine support and verified it with 148 passing tests and four optional research-data skips.

Do not claim production deployment, real airline savings, improved removal-date accuracy or measured live AI accuracy. On LinkedIn, call the video a narrated walkthrough using synthetic data and link the repository. The updated video, guide and synthetic practice data accompany the prediction-audit fixes.
