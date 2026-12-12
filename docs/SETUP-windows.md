> Public release: the app defaults to authored synthetic health fixtures. NASA data and
> NASA-trained models are optional local research inputs and are not distributed.
> See [data provenance](../DATA_PROVENANCE.md) and the [quick workflow](QUICKSTART.md).

# Windows setup

The checked runtime is **Python 3.14.5, Windows x64**. Install that version first
(`python --version` should print 3.14.5). `requirements.txt` pulls in the exact pins from
`requirements.lock.txt`; other Python versions are untested and the pins may not install.
Use an isolated environment.

```powershell
cd C:\path\to\shopvisit-forecaster
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m evals.run --mock --repeats 2
.\.venv\Scripts\python.exe -m streamlit run app.py
```

No activation or PowerShell execution-policy change is needed.
For the copilot, set `ANTHROPIC_API_KEY` in the terminal or `.streamlit/secrets.toml`.
Without a key, the deterministic forecast and mock evaluations still work.

```powershell
.\.venv\Scripts\python.exe mcp_server/server.py
```

The MCP server uses stdio and waits for a client. See `02-mcp-server.md` for configuration.
Point the client at this environment's Python executable.

**Optional research mode only.** The public demo uses synthetic fixtures and needs no model;
no trained model or manifest is distributed. If you have imported NASA data locally (see
[data provenance](../DATA_PROVENANCE.md)) and set `SVF_HEALTH_SOURCE=cmapss`, a local model
is required. The loader checks a runtime manifest and rejects an incompatible Python/library
version. If the model or manifest is missing or incompatible, intentionally retrain:

```powershell
.\.venv\Scripts\python.exe -m svf.rul_model
```

This writes the model and manifest together. Commit/distribute both files together.
After upgrading dependencies, regenerate the dependency lock in a clean environment,
retrain explicitly and rerun all checks. Never load untrusted joblib/pickle artifacts.

Real evaluations make paid API calls: all four variants mean 100 answers plus 100 judge
calls per repeat. Set `PRICE_INPUT_PER_MTOK`, `PRICE_OUTPUT_PER_MTOK`,
`JUDGE_PRICE_INPUT_PER_MTOK` and `JUDGE_PRICE_OUTPUT_PER_MTOK` to the rates for your models.
Defaults are estimates, not a billing quote.

See `05-reliability.md` for scenario sharing and details of the fixes.
