# LinkedIn post - ready to copy

I extended my Engine Shop Visit Forecaster to explore a practical MRO engine-support question:

Which replacement engine can cover a customer's next shop visit, and do the ownership and agreement conditions allow us to allocate it?

The new Engine support workflow checks:

- Verified ownership and owner permission for third-party pooling.
- Configuration eligibility, permitted customers and agreement validity.
- Whether the customer needs a specific engine or any eligible replacement.
- Lease-return deadlines, preparation time and overlapping reservations.
- Saved commitments that remain visible when the app is reopened.

The demo shows a late lease return causing a coverage gap. Changing the scheduled return to meet the preparation deadline makes that engine eligible for a proposed reservation. Confirmation saves the commitment locally.

Built with Python and Streamlit. The wider project includes forecasting, synthetic-history research, prediction auditing, an optional Claude copilot and six read-only MCP tools.

Validation: 148 tests passed, four optional research-data tests skipped, and 200/200 mock harness checks passed.

All data and compatibility labels are fictional. This is a portfolio demo; it does not independently verify agreements, certify interchangeability or establish operational accuracy or savings.

Code, English demo, design guide and sample data:
https://github.com/chadalavadabapiraju-eng/shopvisit-forecaster/pull/2

For MRO and engine-support professionals: what additional condition would you check before reserving an engine for a customer?

#Python #Streamlit #AviationMaintenance #MRO #PredictiveMaintenance
