> Public release: the app defaults to authored synthetic health fixtures. NASA data and
> NASA-trained models are optional local research inputs and are not distributed.
> See [data provenance](../DATA_PROVENANCE.md) and the [quick workflow](QUICKSTART.md).

# 00 · Start here

This repo is one AI system for **engine maintenance planning**, reachable four ways:

| # | Project | What it proves to an interviewer | Doc |
|---|---|---|---|
| 1 | Forecaster app + Claude copilot | You can turn domain logic into a working AI product | [01](01-forecaster.md) |
| 2 | MCP server | You know how AI agents connect to real systems | [02](02-mcp-server.md) |
| 3 | Eval harness | You measure AI quality instead of guessing | [03](03-evals.md) |
| 4 | Architecture diagrams | You can design and explain trade-offs | [04](04-architecture.md) |

**First:** follow [SETUP-windows.md](SETUP-windows.md) to install and run everything.

## The 6 words you must know

- **LLM**: a model that predicts text (Claude). Good at language and reasoning, unreliable at exact arithmetic.
- **Prompt / system prompt**: the instructions you send with every question. The system prompt sets the rules.
- **Context**: everything the model can "see" in one call: rules, data and question. It's limited and costs money per token.
- **Token**: a chunk of text, about ¾ of a word. You pay per input token and per output token.
- **Tool use**: the model asks *your code* to run a function (e.g. `get_llp_status`) and reads the result.
- **Grounding**: making the model answer only from data you provide, not from memory. This is the cure for made-up answers ("hallucination").

## The one sentence that explains this whole repo

> Normal code calculates the forecast; Claude only reads and explains it, grounded by a strict prompt, connected through MCP, and checked by evals.

## Learning order (matches your 2-week plan)

Day 1: run the app → read `svf/forecast.py` → read [01](01-forecaster.md) → run the MCP server → [02](02-mcp-server.md) → run the evals → [03](03-evals.md) → study the diagrams in [04](04-architecture.md) → practise the interview answers at the end of each doc out loud.
