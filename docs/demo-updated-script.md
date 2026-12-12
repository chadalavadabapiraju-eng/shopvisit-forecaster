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

## 01:12 Explain one engine

Engine detail traces a forecast back to its inputs. Compare the competing constraints, examine the temperature trend and inspect life remaining on each part. Replacement flags use exact remaining cycles. The early and late dates are scenario ranges, not calibrated confidence intervals.

## 01:30 Compare spend carefully

Spend versus last year compares customers and planning levers. A customer without a visit last year may use its three year average as reference. Read the effect and risk columns. Moving a visit outside twelve months can defer spend without eliminating it. None of these figures establishes airline savings.

## 01:48 Find structure risks

Structure risk uses synthetic inspection cards to identify frequent findings. Read the sample size and probability range with each flag. The next induction table suggests work to prepare. A flag shows an association in these generated records, not the physical cause of damage.

## 02:06 Try a stress scenario

In Stress scenarios, we changed the fleet multiplier from one to one point two. The learned layer adjusts wear driven dates and ranks structure inspection priorities. Hard part life limits still cap the result. The synthetic generator deliberately contains a stress effect, so learning it demonstrates the mechanism, not real engine behaviour.

## 02:26 Log, then score outcomes

We logged twenty predictions for each layer, then selected Simulate outcomes in the Prediction log. These forty outcomes are fabricated and labeled simulated. Each scenario now saves its stress inputs and synthetic truth, so reopening the app cannot mix scenarios. Changed windows and probabilities remain separate predictions. Outcome corrections retain timestamped revision history.

## 02:49 Test against later years

The Walk forward tab uses a separate frozen history of eighty fictional engines. At each checkpoint, only earlier years are available for training. Compare the historical baseline, stress, cohort and survival versions. The recorded language model judge failed its improvement rule and was not adopted. Passing code checks does not guarantee useful predictions.

## 03:11 Probability improved; dates did not

The previously scored sealed synthetic fleet gives an honest mixed result. Survival improved twelve month removal probability: Brier score fell from zero point one zero four to zero point zero eight four. Date error increased from about one hundred twenty two to one hundred thirty three days. Calibrated window coverage was seventy one percent, below the nominal eighty percent. The holdout was not rescored for this video.

## 03:35 Claude explains computed results

The optional copilot explains the baseline Python forecast. It does not generate the maintenance calculations, and it is not automatically connected to every research scenario. Here the application asks for an Anthropic key. No live answer is invented. Six read only MCP tools also expose the shared baseline plan to an agent.

## 03:56 Open the dummy data

Open the supplied demo data zip. Start with the twenty row fleet CSV, join part and temperature records by engine serial number, then inspect the visit ledger and log cards. The pack includes a data dictionary, scenario assumptions, checksums and the unchanged five year development workbook. It deliberately excludes the spent sealed holdout.

## 04:17 What you can confidently share

The refreshed review passed one hundred twenty eight tests, with four optional NASA tests skipped, and two hundred mock harness checks. Eleven regressions cover the new audit and scenario fixes. Share this as a synthetic data portfolio and research demo. Use the design guide for all ten tabs, AI roles and limitations. Before operational use, validate independent data and test a secured hosted deployment.