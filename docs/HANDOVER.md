# Handover

## What is in this repository

A local Streamlit planning app, six read-only MCP tools, regression tests, a mock/live
copilot evaluation harness, pinned dependencies, GitHub Actions, an English demo video,
and MIT-licensed original code. Public mode uses authored synthetic health fixtures.
No NASA data, NASA-trained model or API key is included in the public repository.

## Run

Use Windows x64 and Python 3.14.5 (the tested runtime; install it first). From the repository
folder (`requirements.txt` installs the exact pins in `requirements.lock.txt`):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Use the URL printed by Streamlit. To match the video exactly, set
`$env:SVF_PLAN_DATE="2026-11-15"` before launching. Otherwise the app starts from today.
The video is an edited capture of real app interactions with synthetic English narration;
it is not an unedited real-time screen recording. Captured interactions are held on screen
longer for explanation. B-roll consists of authored title/command cards and callouts.

## Operator workflow

Set assumptions -> Fleet plan -> Calendar/spare gaps -> Engine detail -> What-if -> CSV export.

At the video's fixed date and default assumptions, the synthetic plan has two visits in
12 months and sixteen in 36 months. The rounded 36-month illustrative budget is USD
149â€“181 million, computed from synthetic fleet data and placeholder cost assumptions, not
real quotes. Increasing spares from two to four reduces the first shortage's maximum
from three engines to one. It does not remove every shortage or move engine removal dates.
The recording's real exported CSV was checked for all twenty engine rows.

Download scenario assumptions separately. To share with MCP, set `SVF_SCENARIO_FILE` to
that JSON's absolute path and use the same `SVF_PLAN_DATE` in both processes.
MCP startup: `.\.venv\Scripts\python.exe mcp_server/server.py`.
The server uses stdio, so waiting silently is normal. See `02-mcp-server.md`.

## Copilot

An Anthropic API key is optional and only needed for live copilot answers/evals.
Set it locally as `ANTHROPIC_API_KEY` or use the masked sidebar input. No key was available
for this recording: the real key-required message is shown, and no response was mocked.
Check the provider's current model access and pricing before live use. Do not commit keys.

## Checks

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m evals.run --mock --repeats 2
```

The public suite includes tests for forecast constraints, coverage, strict evaluation
grading, scenario consistency, synthetic health mode and the optional archive importer.
Four NASA artifact tests are intentionally skipped unless `SVF_TEST_CMAPSS=1` is set.
Mock eval pass rates are harness checks, not proof of real AI accuracy or cache savings.

## Research mode and license

Read `../DATA_PROVENANCE.md` before acquiring optional NASA inputs. Import the official
archive with `scripts/import_cmapss.py`, train explicitly with `python -m svf.rul_model`,
and set `SVF_HEALTH_SOURCE=cmapss`. The public default is `synthetic`.
The MIT license covers original code/docs/fixtures; it does not relicense NASA inputs.
The NASA catalog's unspecified dataset license has not been replaced by an invented license.
Local research files are retained but excluded from Git/public archives.

## Scope

This portfolio demonstrates planning logic, interface design, agent tools and evaluations.
It is not validated for operational maintenance decisions. It forecasts each engine's
next visit only; confidence calibration, recurring visits, slot optimization, real quotes,
authentication and production monitoring are future work.

## Subsequent review

See [RELEASE_REVIEW.md](RELEASE_REVIEW.md) before the next release. The original video
records the initial public version; the workflow still applies, but fractional assumptions
now use number inputs and external scenario changes reset the controls automatically.

## Combined branch handover

The integration with docs-and-predictions retains the spend, structure-risk, stress,
walk-forward and prediction-log tabs, the frozen case files/cohorts, the recorded
prediction-judge experiment, and the censoring-aware survival model. See
[INTEGRATION_REVIEW.md](INTEGRATION_REVIEW.md) for the combined results and exact branch IDs.
The original five-tab video predates these features; refresh it for the combined UI.
Operational calibration and external validation remain future work even though the
synthetic survival experiments implement cross-fitted interval calibration.
