> Public release: the app defaults to authored synthetic health fixtures. NASA data and
> NASA-trained models are optional local research inputs and are not distributed.
> See [data provenance](../DATA_PROVENANCE.md) and the [quick workflow](QUICKSTART.md).

# Reliability changes

## Forecast constraints and coverage

A fitted or latest observed EGT margin at/below the planning floor now forces immediate
removal, even if the fitted slope is flat or positive. Invalid or duplicate history samples
are rejected. Parameters, utilisation, RUL predictions and LLP data are checked before use.
Empty fleets return empty plans/coverage; missing and duplicate prediction IDs fail clearly.

LLP remaining life is a cycle constraint. The early/late LLP scenarios consume the same
buffered life at 110%/90% of nominal utilisation. Other drivers' late cycle estimates are
capped at the LLP buffer. A late calendar date can exceed the nominal-utilisation date
because it assumes slower flying; it must not be used at nominal utilisation. The ranges
are heuristic scenario ranges, not calibrated probability intervals.

Spare occupancy uses [removal date, return date), includes the final visit's whole TAT,
and no longer stops after 1,100 days. Explicit horizons that truncate visits are rejected.
Coverage uses central visit dates; it does not claim worst-case coverage across uncertainty
scenarios. It models each engine's next visit only, without recurring visits or shop capacity.

## Evaluation harness

All four combinations are available: `v1-nocache`, `v1-cache`, `v2-nocache`, `v2-cache`.
Compare prompts at the same cache setting and caching within the same prompt version.
`--repeats N` repeats cases; actual cache-hit/write token counts are recorded. No run is
assumed cold just because it starts first: provider caches may already be warm.

The driver and Q3 answers are derived from the snapshot. Small fleets and missing driver
categories are handled. The false-premise date is always different from the actual date.
A judge must return strict JSON with a boolean `pass` and string `reason`; malformed
responses fail. API errors are retained as failed cases without discarding other results.
Reports are UTF-8 and include estimated copilot and judge costs. Failures give exit code 1.
Invalid variant/case selections fail rather than silently evaluating nothing.

```powershell
python -m evals.run --mock --repeats 2
python -m evals.run --variants v2-nocache,v2-cache --repeats 3
```

Mock runs validate harness plumbing using expected text. They are not evidence of live
copilot correctness, prompt quality, actual latency or cache savings. Live grading still
needs human spot checks. Token rates are configurable estimates.

## Scenario consistency

The app now builds forecasts through `svf.service`. Each snapshot has an identifier based
on its planning date and effective assumptions. Changing a scenario clears old chat before
another question is sent. Calendar bars use the actual early/late endpoints.
The copilot context includes all LLPs and deterministic 12-/36-month budget summaries.

The MCP process refreshes when the shared date or assumption file changes; its summary
returns the effective parameters and scenario ID. Spare results include their coverage dates.
UI slider changes are local until exported. To share a UI scenario with MCP:

1. Click **Export scenario assumptions** in the app and save `scenario.json`.
2. Set the same date and the absolute file path for both processes:

```powershell
$env:SVF_PLAN_DATE = "2026-11-15"
$env:SVF_SCENARIO_FILE = "C:\path\to\scenario.json"
python -m streamlit run app.py
```

Set the same environment variables in the MCP client's server configuration. The selected health source's measured RMSE or assumed synthetic spread overrides any `rul_rmse` in the file. The app initializes from shared assumptions and resets its widgets when the shared file changes.
Fractional utilisation and health parameters retain their precision. Integer slider bounds
expand to include imported values; float parameters and the build goal use number inputs.

## Reproducible deployment

`requirements.txt` installs the exact runtime closure in `requirements.lock.txt`.
`.python-version` records Python 3.14.5. The tested platform is Windows x64; the pywin32
pin is conditional for Windows. No claim is made that other platforms have been tested.

`models/rul_model.json` records Python major/minor and ML package versions, feature order,
rolling window, RUL cap, dataset SHA256 hashes, artifact SHA256 and capped-target metrics.
Loading checks the manifest before deserializing. Startup never silently trains.
The hash detects accidental changes; it does not authenticate an untrusted artifact.
Use only trusted model files. Retraining is explicit with `python -m svf.rul_model`.

The optional research health model remains a NASA simulation demo; default public mode uses authored fixtures. Its simulated-to-flight-cycle multiplier
is an assumption; these fixes do not validate it for operational engine maintenance.

## Follow-up release review

See [release review](RELEASE_REVIEW.md) for the verified rounding, scenario import,
copilot context, grading and error-handling fixes after the initial public release.
