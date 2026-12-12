# English demo narration

Actual application captures, edited for clarity. Microsoft Zira synthetic English narration.
No live AI completion was recorded because no Anthropic key was configured.

## 00:00 — Engine Shop Visit Forecaster

Welcome to Engine Shop Visit Forecaster. This walkthrough uses the real application, with a fictional fleet and clearly labelled synthetic health inputs.

## 00:10 — Start the application

Clone the repository, create a virtual environment, install the pinned requirements, and launch Streamlit. The basic planning demo needs no API key and no NASA download.

## 00:23 — Set your planning assumptions

Open the sidebar. Choose the planning date, utilisation, E G T floor, and life limited part build goal. The plan recalculates from these assumptions.

## 00:36 — Find the next removal

The Fleet plan shows the next removal for every engine, its removal driver, planned work, parts to replace, and illustrative cost range.

## 00:47 — See the shop workload

Open Calendar to see when shop visits cluster. The bars show scenario ranges, while the diamond marks each central forecast date.

## 00:57 — Check spare-engine gaps

The spare coverage chart compares engines in the shop with available spares. Where the blue area crosses the dashed line, the plan has a shortage.

## 01:07 — Understand why it comes off

Open Engine detail and select an engine. Compare the three removal drivers, then inspect its E G T trend and the parts highlighted for replacement.

## 01:18 — Inspect EGT and part life

Here, E G T deterioration drives the removal. The parts chart identifies the planned replacements. These ranges are illustrative scenarios, not calibrated confidence intervals.

## 01:32 — Change the spare assumption

Now change spare engines from two to four. In this scenario, the first shortage falls from three engines to one. The remaining warning makes the trade off visible.

## 01:43 — Verify the new plan

The updated warning confirms a smaller shortage. More spares improve coverage, while the engine removal forecasts remain unchanged. The scenario identifier updates with the assumption.

## 01:57 — Download the plan

Return to Fleet plan and click Download plan, C S V. This walkthrough downloaded and checked the real file: all twenty engine rows are present.

## 02:08 — Ask a planning question

The Copilot tab offers planning questions. There is no Anthropic key configured here, so the real app asks for one. No A I answer has been fabricated.

## 02:20 — Your portfolio handover

The public release contains M I T licensed code, a quick workflow, tests, and handover notes. NASA data and trained artifacts stay local. Use this as a portfolio demonstration.
