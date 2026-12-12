# Release review — 12 December 2026

> Historical scope: the counts below describe the release-hardening branch alone,
> before integration with docs-and-predictions. For the combined test results and
> synthetic-model caveats, see [INTEGRATION_REVIEW.md](INTEGRATION_REVIEW.md).

Baseline: public commit `390b840`. No newer Claude feature changes were found. This review
fixes remaining issues in that baseline on local branch `codex/release-hardening`.
The review branch has not been pushed, merged or released to GitHub.

## Bugs fixed

| Issue | Effect | Fix |
|---|---|---|
| Shared scenario precision | UI truncated fractional utilisation and health scale, so it could disagree with MCP for the same file | Preserve fractional values with number inputs; initialize controls from a configuration identity |
| Shared file edits during an open session | Widget state could retain old values after the external file changed | Reset configuration-dependent widget keys when the file's effective assumptions change |
| LLP rounding at the build-goal boundary | The visit budget could include a part while MCP/plot marked it as retained | Keep exact visit cycles for every replacement decision; round only the display field |
| Missing copilot metadata | Operator, engine type and last visit date were unavailable to otherwise valid questions | Include fleet identity, health source and last-service history in the grounding context |
| Judge trust boundary | Grading rubric and candidate text occupied the same user message | Put the rubric in the system message; encode candidate evidence as JSON. This reduces ambiguity but is not proof of injection immunity |
| Token-limit truncation | An incomplete answer or judge result could be scored as a pass | Record stop reasons; fail truncated evaluations and visibly report truncated streams |
| Raw provider errors in the UI | Error text could disclose provider payload details | Show useful generic errors without echoing raw exception messages |
| Invalid health-source spelling | The sensor helper could silently generate synthetic data for an unknown source | Reject unknown sources explicitly |

The regression cases reproduced the failures before the fixes and passed afterward.
The optional NASA metrics panel's Markdown indentation was also corrected.

## Public regression check

Command: `python -m unittest discover -s tests -v`.
Result: **42 tests executed: 38 passed, 4 optional NASA artifact tests skipped**.
Includes initial forecast/coverage tests and the new scenario, rounding, error,
truncation, context and grading regressions. `git diff --check` passed.

## MCP transport check

The suite launches the actual server as a subprocess and connects with the pinned MCP
client over stdio. All six tools returned valid responses; all exposed read-only hints;
an unknown ESN returned a deliberate tool error. This tests the protocol and server.
A human-operated Claude Desktop conversation has not been demonstrated by this review.

## Evaluation harness check

`python -m evals.run --mock --repeats 2`: **200/200 mock checks passed**, covering 25 cases
across four prompt/cache variants and two repeats. Mock mode uses expected text and does
not measure real model accuracy, latency, prompt-injection resistance or cache savings.

## Optional local research check

`SVF_TEST_CMAPSS=1 python -m unittest discover -s tests -p test_integration.py -v`:
all six integration tests passed, including the four optional artifact checks.
This used existing local, ignored research inputs and model files. No research artifacts
were added to the public change. Dependency verification (`python -m pip check`) passed.

## Before the next GitHub update

1. Review this branch and rerun GitHub Actions on its commit before merging. The earlier
   public main's green CI does not validate these new changes.
2. Keep the secret/data scan: raw NASA text files, model/manifest, environment files and
   API keys must remain excluded. The code's MIT license does not license NASA inputs.
3. Refresh screenshots/video if you want exact UI parity: the original video remains a
   valid workflow walkthrough, but some sliders are now precise number inputs.
4. Tag a version only after the branch checks pass. Document synthetic fixtures, heuristic
   scenario ranges, next-visit-only coverage and the supported Windows/Python runtime.

## Before advertising live AI results

No Anthropic key was available and no paid API calls were made in this review.
Test a real answer, a follow-up, unknown-engine refusal, changed-scenario chat reset and
provider failure. Then run the real 25-case harness with current model access/token rates,
repeat comparisons with the same cache setting, and retain dated results with token usage.
Spot-check the judge's decisions manually. Do not infer real scores from mock results.

Connecting the MCP server in Claude Desktop and demonstrating a real tool-assisted question
would strengthen the interview demo. A hosted synthetic demo URL is optional; validate its
hosting runtime separately before claiming deployment support beyond Windows x64.

## Resume wording supported now

Suggested factual description:

> Built a Python/Streamlit engine-maintenance planning portfolio demo for a synthetic
> 20-engine fleet, covering removal drivers, LLP replacement budgets and spare coverage;
> exposed six read-only MCP tools and implemented a 25-case AI evaluation harness.

You can also describe regression tests, pinned dependencies, GitHub Actions, and the
English walkthrough. Describe the Claude copilot as an optional API integration with
live provider validation pending until it has actually been exercised.

Do not claim production deployment, airline savings, validated real-world failure
prediction, RAG, measured cache savings, 100% AI accuracy or injection-proof security.
If discussing the separate NASA model, explicitly say FD001, 100 held-out simulated
engines and RUL capped at 125; do not present synthetic public-demo fixtures as ML predictions.

## Later product work

Real fleet CSV ingestion, recurring visits, shop-slot optimization, calibrated intervals,
engine-grouped validation/baselines for ML, and production authentication/audit monitoring
are future work. They are not prerequisites for an honestly labeled portfolio demo.
