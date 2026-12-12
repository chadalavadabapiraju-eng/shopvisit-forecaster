# Trial integration review — 12 December 2026

## Branches and isolation

Starting public baseline: `390b840`.

- Research/documentation branch: `docs-and-predictions` at `6bc426f`.
- Release hardening branch: `codex/release-hardening` at `091ac85`.
- Combined local branch: `codex/docs-predictions-integration` in a separate workspace clone.

Both inputs were clean when the trial began. Their branch pointers and worktrees were
left unchanged. Nothing was pushed to GitHub and no pull request was opened.
Git auto-merged app.py and the handover without textual conflicts. Behavioral integration
still needed review; a text-clean merge alone was not treated as verification.

## Integration adjustments

The hardened UI accepts imported LLP build goals below the old 5,000-cycle minimum.
The new spending lever could subtract 2,000 and produce zero, violating Params' positive
build-goal constraint and crashing the eager-rendered app. A new regression reproduced
this failure. The lever now floors its result at one cycle and the regression passes.

The inherited banner said no trained model was used. That described the original
health-fixture-only demo, but not the added synthetic-history models. The banner now
explicitly says learned analysis models use synthetic history.

The historical release-hardening report is labeled as historical. Its 42-test counts
must not be used as the result for this combined branch.

## Full test suite

Command: `.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v`.

**121 tests executed: 117 passed, 4 optional NASA artifact tests skipped.**
Run duration: 51.7 seconds on this machine. Tests cover both branches, including:

- Scenario import precision, shared-file refresh, LLP flags and safe provider errors.
- Copilot context, strict grading, token truncation and actual six-tool MCP stdio transport.
- Spend levers, structure risk, append-only prediction logging and stress scenarios.
- Frozen-data integrity, as-of filtering, cohort selection and frozen prediction checks.
- Recorded judge contracts and reproducible verdicts.
- Survival fitting, censoring, probability/quantile consistency, calibration and walk-forward integration.

The four optional NASA tests are skipped because this clean clone intentionally does
not contain the separate NASA research artifacts. No failure is hidden by those skips.

## Mock evaluations

Command: `.\.venv\Scripts\python.exe -B -m evals.run --mock --repeats 2`.

**200/200 checks passed**: 25 cases, four prompt/cache combinations, two repeats.
These validate harness plumbing; they are not measurements of live AI accuracy, latency,
prompt-injection resistance or provider cache savings. No paid copilot calls were made.

## Dependencies and release checks

The merged requirements lock installed in a fresh Python 3.14.5 virtual environment.
It retains the research branch's openpyxl/et-xmlfile pins. `python -m pip check`,
`git diff --check` and `git diff --cached --check` passed.
The public tree was scanned for common credential patterns and accidental NASA/model,
local log or virtual-environment inclusion before the local merge commit.

## Research evidence preserved

No changes were made to survival.py, walkforward.py, cohort.py or judge.py during this
integration. The frozen five-year workbook/hash, sealed holdout workbook/hash, holdout
usage log and sealed result were verified unchanged against docs-and-predictions.
The sealed holdout was not rescored, burned or regenerated.

Keep the interpretation in 06-insights.md: the synthetic sealed result favored survival
for removal probability, not removal-date accuracy; calibrated window coverage remained
below nominal 80%. Development seeds, the judge experiment and holdout all come from one
simulator. They do not establish real-world accuracy, airline savings or generalization
to an independent process. The mock copilot evaluations are a separate experiment from
the recorded synthetic prediction-judge study.

## Next step, after review

Review this integration branch, then push it once and open one PR against main when
authorized. Run hosted CI on that exact commit before merging. Neither original branch
needs to be rewritten. Refresh the demo for the ten-tab UI before presenting it as a
current end-to-end feature walkthrough. Live copilot validation and a human-operated
Claude Desktop conversation remain separate follow-ups.
