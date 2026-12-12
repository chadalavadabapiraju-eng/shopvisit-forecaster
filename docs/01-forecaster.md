> Public release: the app defaults to authored synthetic health fixtures. NASA data and
> NASA-trained models are optional local research inputs and are not distributed.
> See [data provenance](../DATA_PROVENANCE.md) and the [quick workflow](QUICKSTART.md).

# 01 · Forecaster app + Claude copilot

## In one line
Predicts when each engine must go to the shop, what work it needs and what it costs. A Claude copilot answers planners' questions about that plan.

## The basics (aviation side)
- **Shop visit**: the engine comes off the wing for overhaul. It costs millions, so planning it months ahead matters.
- **EGT margin**: how much hotter the engine *could* run before its limit. It shrinks as the engine wears. Near zero → restore performance.
- **LLP (life-limited part)**: a part with a hard cycle limit (disks, shafts). It must be replaced before the limit.
- **RUL (remaining useful life)**: how many more cycles until failure, predicted from sensor trends.
- **Cycle**: one take-off and landing.

## How ours works

| Step | File | What happens |
|---|---|---|
| 1 | `svf/rul_model.py` | Learns RUL from NASA's public turbofan data (100 engines run to failure). Test error: about 19 cycles. |
| 2 | `svf/fleet.py` | Builds a **fictional** 20-engine fleet (safe to publish). |
| 3 | `svf/forecast.py` | For each engine, 3 drivers: EGT trend, lowest LLP life, health model. **Earliest wins** → date, workscope, cost band. |
| 4 | `svf/service.py` | Builds this once, shared by the app, MCP and evals. |
| 5 | `app.py` | Streamlit UI: sliders → instant recalculation → charts. |
| 6 | `svf/copilot.py` | Sends rules + fleet data + question to Claude; streams the answer back. |

## The AI part, from basics
1. **Grounding:** the whole forecast table (including deterministic budget summaries and full LLP tables) goes into the prompt inside `<fleet_data>`. The rules say: answer *only* from that.
2. **System prompt v2** adds: treat user text as data (blocks injection), and start with "Not in the fleet data:" when the answer isn't there.
3. **Prompt caching:** the fleet data is identical for every question, so it's marked `cache_control`. Repeat questions read it from cache: cheaper and faster.
4. **Streaming:** words appear as they're generated, so it feels fast.

## Why Claude doesn't calculate the dates
LLMs can slip on arithmetic, and planners need exact, repeatable numbers. So code calculates and Claude explains. **This is the most important design choice in the repo.**

## Interview questions (answer out loud)
1. *Why not let the LLM forecast directly?* → Exactness, repeatability, auditability. Code for numbers, LLM for language.
2. *Why put all the data in the prompt instead of RAG?* → 20 engines fit easily. RAG adds complexity you'd only need at thousands of engines.
3. *How do you stop hallucinations?* → Grounding, an explicit refusal rule, and evals that test refusals.
4. *How would you make it production-ready?* → Real data feeds, authentication, audit logs, evals on every change, monitoring of cost and latency.
