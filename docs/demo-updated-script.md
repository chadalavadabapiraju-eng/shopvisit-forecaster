# Updated English demo

Actual app screenshots captured from merged main, edited as a narrated still-screen walkthrough. Microsoft Zira synthetic English narration. Captions burned into video and supplied separately. No live AI response was recorded. Planning date 2026-11-15.

## 00:00 A maintenance planning demo

This is the updated Engine Shop Visit Forecaster. It explores engine removals, maintenance costs and spare coverage. We will follow the real application, including the features added in the Claude branch. Every asset and operating record shown here is fictional.

## 00:16 Set your assumptions

Start in the sidebar. Set the planning date, utilisation, temperature margin floor and life limited part buffer. The build goal controls part replacement at the visit. Expand Spares and shop for turnaround and available engines. This walkthrough uses the fixed date shown in the data pack.

## 00:35 Read the fleet plan

The fleet plan combines three removal constraints: temperature margin, part life and the health scenario. The earliest one wins. Review the reason, workscope and cost band, then use Download plan to export a CSV. The public health values are authored fixtures, not a trained health model.

## 00:53 Check the calendar

Open Calendar to see clustered removals, annual budget ranges and spare coverage. Coverage extends through the last planned turnaround. More spares improve coverage; they do not change the underlying wear forecast. These are each engine's next visits, rather than a complete repeated maintenance schedule.

## 01:12 Check who may use the engine

Engine support adds a named engine register. Expand the editors to review ownership, serviceability, fictional configuration approvals and owner pooling permission. Third party use requires an allowed agreement, an eligible customer and validity covering the full reservation. Unknown or prohibited consent blocks allocation. These are entered demo records, not an automatic legal or OEM approval.

## 01:36 Find the specific-engine return gap

A support contract can require a particular engine serial number, or any eligible replacement. This customer requires POOL zero zero one. Its earliest removal is the first of April twenty twenty seven. With thirty days for inspection, transport and preparation, the engine must return by the second of March. Its current lease returns on the eleventh of April, so the requirement is uncovered.

## 02:00 Bring the scheduled return forward

In the actual lease date editor, we change the scheduled return to the second of March twenty twenty seven. The requirement becomes a proposed allocation because this date meets the preparation deadline and the other checks pass. This is a planning assumption. The software does not renegotiate the lease or prove that the engine has physically returned.

## 02:19 Confirm proposals locally

Review the proposal and eligibility reasons, then select Confirm proposed engine reservations. The application saves the edited records and proposed commitments locally. It reserves preparation time before the early removal through the late removal, shop turnaround and recovery. Specific engine obligations remain protected even if a return is late. No lease is issued and no customer is notified.

## 02:43 Reopen and verify reservations

After reloading the app, the thirteen confirmed reservations remain and the seven uncovered requirements are still visible. The planner never substitutes an engine silently when a specific serial number is required. Cancel and save a reservation to release its capacity. Export support JSON separately from baseline assumptions. This local single user prototype is not a dispatch or contract execution system.

## 03:07 Explain one engine

Engine detail traces a forecast back to its inputs. Compare the competing constraints, examine the temperature trend and inspect life remaining on each part. Replacement flags use exact remaining cycles. The early and late dates are scenario ranges, not calibrated confidence intervals.

## 03:25 Compare spend carefully

Spend versus last year compares customers and planning levers. A customer without a visit last year may use its three year average as reference. Read the effect and risk columns. Moving a visit outside twelve months can defer spend without eliminating it. None of these figures establishes airline savings.

## 03:43 Find structure risks

Structure risk uses synthetic inspection cards to identify frequent findings. Read the sample size and probability range with each flag. The next induction table suggests work to prepare. A flag shows an association in these generated records, not the physical cause of damage.

## 04:01 Try a stress scenario

In Stress scenarios, we changed the fleet multiplier from one to one point two. The learned layer adjusts wear driven dates and ranks structure inspection priorities. Hard part life limits still cap the result. The synthetic generator deliberately contains a stress effect, so learning it demonstrates the mechanism, not real engine behaviour.

## 04:21 Log, then score outcomes

We logged twenty predictions for each layer, then selected Simulate outcomes in the Prediction log. These forty outcomes are fabricated and labeled simulated. Each scenario now saves its stress inputs and synthetic truth, so reopening the app cannot mix scenarios. Changed windows and probabilities remain separate predictions. Outcome corrections retain timestamped revision history.

## 04:44 Test against later years

The Walk forward tab uses a separate frozen history of eighty fictional engines. At each checkpoint, only earlier years are available for training. Compare the historical baseline, stress, cohort and survival versions. The recorded language model judge failed its improvement rule and was not adopted. Passing code checks does not guarantee useful predictions.

## 05:06 Probability improved; dates did not

The previously scored sealed synthetic fleet gives an honest mixed result. Survival improved twelve month removal probability: Brier score fell from zero point one zero four to zero point zero eight four. Date error increased from about one hundred twenty two to one hundred thirty three days. Calibrated window coverage was seventy one percent, below the nominal eighty percent. The holdout was not rescored for this video.

## 05:31 Claude explains computed results

The optional copilot explains the baseline Python forecast. It does not generate the maintenance calculations, and it is not automatically connected to every research scenario. Here the application asks for an Anthropic key. No live answer is invented. Six read only MCP tools also expose the shared baseline plan to an agent.

## 05:52 Open the dummy data

Open the supplied demo data zip. It includes the twenty engine fleet, part and temperature records, visit history, inspection cards and the unchanged five year development workbook. The new engine support JSON contains eight fictional pool engines, permissions and twenty customer support contracts. Import it in Engine support to practice the flow. The spent sealed holdout is deliberately excluded.

## 06:16 What you can confidently share

The updated application passed one hundred forty eight tests, with four optional NASA tests skipped, and two hundred mock harness checks. Twenty new tests cover engine support, including the real confirmation and reopening flow. Share this as a synthetic data portfolio and research demo. The design guide explains all eleven tabs, AI roles and limitations. Independent operational validation and hosted deployment hardening remain future work.