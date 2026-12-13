# Engine Shop Visit Forecaster

A portfolio demo for **when an engine needs a shop visit, what work to plan, the cost
range, and whether spare engines cover the workload**.

Python calculates the plan. An optional Claude copilot explains it. Six read-only MCP
tools let an agent query the same scenario. The default app uses a fictional fleet and
**authored synthetic health fixtures**, and runs without an API key or external dataset.

[Watch the updated narrated demo](docs/demo-updated.mp4) · [Design and user guide](docs/DESIGN-GUIDE.pdf) · [Synthetic data pack](docs/demo-data.zip) · [Quick workflow](docs/QUICKSTART.md) · [Spend, structure risk & prediction log](docs/06-insights.md)

The video covers all eleven tabs using actual app screenshots and English synthetic
narration. The **Engine support** flow shows ownership/pooling checks, a late-return gap,
editing the scheduled return, confirming reservations and reopening the saved plan.
It is an edited still-screen walkthrough; no live AI response was recorded.
The [design guide source](docs/DESIGN-GUIDE.md) includes review findings, AI roles and
the prediction-audit fixes and remaining deployment work. Regenerate the practice data pack with
`python scripts/export_demo_data.py` in synthetic mode.

[Copy-ready LinkedIn post](docs/LINKEDIN-POST.md) · [Five discussion questions and answers](docs/DISCUSSION-QUESTIONS.md)

[Short engine-support demo](docs/demo-engine-support.mp4): pooling permission, lease-return
correction, reservation confirmation and reopening. Suitable for sharing alongside the post.

![App overview](docs/screenshot.png)

## Run locally

Tested on **Windows x64, Python 3.14.5**. From this project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`.

## Workflow

**Set assumptions → review fleet plan → inspect calendar and spare gaps → drill into an
engine → compare a what-if scenario → export CSV.**

1. Set the planning date, utilisation, EGT floor and LLP build goal in the sidebar.
2. Use **Fleet plan** for dates, removal drivers, workscopes and illustrative budgets.
3. Use **Calendar** to find clustered removals and spare-engine shortfalls.
4. Use **Engine detail** to inspect EGT trends, LLP replacements and synthetic health curves.
5. Change spares, turnaround or utilisation; compare the updated plan and export it.
6. Optionally add your Anthropic key to use **Copilot**. Never commit the key.

## What this demonstrates

- Three removal drivers: EGT margin, buffered LLP life, and a health/RUL scenario.
- Heuristic early/late ranges with LLP constraints enforced at each scenario's utilisation.
- Full next-visit coverage, including every shop turnaround.
- Named replacement-engine eligibility based on entered ownership, configuration and
  pooling permissions; specific-engine return obligations, lease conflicts and local reservations.
- Shared scenario identities, chat reset on assumption changes, deterministic budget summaries.
- Four prompt/cache evaluation combinations, strict judge output, recorded API failures and cost estimates.
- Exact dependency lock and Windows CI checks.

In **Engine support**, edit the five record tables, review eligibility and return deadlines,
then confirm proposed reservations locally. Records persist in ignored `var/engine_support.json`
(override with `SVF_SUPPORT_FILE`). Import/export support JSON separately from baseline assumptions.
Missing consent blocks third-party pooling. All ownership/configuration records are fictional;
the app does not interpret agreements or certify installation eligibility. The sidebar spare
count remains a separate aggregate scenario and is not a count of eligible named engines.

## Validate

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m evals.run --mock --repeats 2
```

Mock evaluations check the harness, not real copilot quality. Live Claude calls require
an API key and incur provider charges. Optional local NASA model tests are skipped in
the public checkout because no research data or trained artifacts are distributed.

MCP: `.\.venv\Scripts\python.exe mcp_server/server.py`.
See [MCP setup](docs/02-mcp-server.md), [reliability notes](docs/05-reliability.md), and
[Windows setup](docs/SETUP-windows.md).

## License, data and limits

Original code, docs and synthetic fixtures: **MIT**, see [LICENSE](LICENSE).
The [data provenance note](DATA_PROVENANCE.md) separates the code license from the optional
NASA C-MAPSS workflow. Raw NASA data and NASA-trained artifacts are excluded from Git;
research mode requires user-acquired inputs and explicit local training.

This is a demonstration, not an operational maintenance planning system. The fleet,
LLP limits, prices, health fixtures and costs are illustrative. Scenario ranges are not
calibrated confidence intervals. The simulator-to-flight-cycle multiplier is an assumption.
No NASA, airline or engine-manufacturer endorsement is implied.
