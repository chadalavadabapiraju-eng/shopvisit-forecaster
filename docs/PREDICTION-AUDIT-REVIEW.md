# Prediction audit and scenario fixes

This change fixes lost revisions and mixed-scenario demo scoring in the merged
application. It also refreshes the English walkthrough, design guide and synthetic
practice data.

## Behavior

- Changing a prediction window, probability or scenario retains a new immutable prediction,
  even if its point date or finding label stays the same. Exact repeats add no rows.
- Stress scenario IDs include the baseline, all engine ratings and module multipliers.
  Baseline finding thresholds are also represented in analysis identity.
- Both comparison layers persist the same scenario manifest and synthetic truth.
  Simulation retrieves this data after reopening and shares fabricated events only
  within that scenario. Stale session truth is ignored.
- Corrections append timestamped outcome history and update the current projection
  atomically. Reports distinguish scenarios and simulated versus recorded outcomes.
- The UI exposes stored manifests and outcome history in an expander.

## Existing databases

Opening a legacy database atomically rebuilds the prediction uniqueness constraint.
Prediction IDs, outcomes and their links remain intact. Existing current outcomes become
the first known history revisions. Missing original scenario inputs and already overwritten
old outcome revisions cannot be reconstructed; legacy rows are identified as `legacy:*`.
The migration is automatic; no database deletion or holdout regeneration is required.
As with any local database upgrade, keep a copy of valuable logs before upgrading.

## Validation

132 tests executed: **128 passed, 4 optional NASA-artifact tests skipped**.
Eleven added regressions cover windows, probabilities, manifest identity, persisted truth,
cross-scenario override rejection, correction history, rollback, source-separated
calibration, legacy migration and reopening, and the real Streamlit two-scenario flow.

Mock evaluations: **200/200 passed**. Dependency check and whitespace checks passed.
Mock results establish harness plumbing only; no paid live copilot run was made.
The sealed holdout and its stored score are unchanged and were not rescored.

## Deliverables and limits

- `demo-updated.mp4`: English synthetic narration over actual app screenshots, with captions.
- `DESIGN-GUIDE.pdf` and `.md`: workflow, architecture, all tabs, AI roles, findings and limits.
- `demo-data.zip`: public synthetic CSV inputs/outputs, data dictionary, manifest and unchanged
  five-year development workbook; regenerate with `scripts/export_demo_data.py`.

This remains a synthetic-data portfolio demo. Independent operational validation,
calibrated ranges, live AI evaluation and hosted deployment hardening remain separate work.
