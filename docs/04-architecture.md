> Public release: the app defaults to authored synthetic health fixtures. NASA data and
> NASA-trained models are optional local research inputs and are not distributed.
> See [data provenance](../DATA_PROVENANCE.md) and the [quick workflow](QUICKSTART.md).

# 04 · Architecture

Four diagrams, then the design decisions behind them. GitHub draws these automatically.

## 1. The whole system

```mermaid
flowchart LR
    subgraph Data["Data (offline)"]
        CM["NASA C-MAPSS<br/>turbofan sensor data"]
        FL["Fictional fleet<br/>20 engines · LLPs · EGT history"]
    end
    subgraph Core["svf/ core (pure Python, no AI)"]
        RUL["RUL model<br/>gradient boosting"]
        FC["Forecast engine<br/>3 drivers → earliest wins"]
        SVC["service.py<br/>one shared snapshot"]
    end
    subgraph Front["Ways in"]
        APP["Streamlit app<br/>+ Claude copilot"]
        MCP["MCP server<br/>6 read-only tools"]
        EV["Eval harness<br/>25 test cases"]
    end
    CM --> RUL --> FC
    FL --> FC --> SVC
    SVC --> APP
    SVC --> MCP
    SVC --> EV
    APP -->|"question + fleet context"| CL[("Claude API")]
    EV -->|"questions + judge"| CL
    MCP -->|"tool results"| CD["Claude Desktop<br/>or any MCP client"]
```

**Key idea:** the numbers are calculated by normal code, and Claude only explains them. The AI never computes a date or cost itself.

## 2. Copilot request (Project 1)

```mermaid
sequenceDiagram
    actor U as Planner
    participant A as Streamlit app
    participant F as Forecast engine
    participant C as Claude API
    U->>A: Changes sliders (utilisation, spares…)
    A->>F: Recalculate forecast (≈ms, no AI)
    F-->>A: Table: dates, drivers, costs
    U->>A: "Which engines are due next year?"
    A->>C: System prompt v2 + cached fleet context + question
    Note over C: Guardrails: answer only from fleet_data,<br/>say "Not in the fleet data" otherwise,<br/>ignore injected instructions
    C-->>A: Streamed answer (tokens appear as they arrive)
    A-->>U: Answer citing ESNs and dates
```

## 3. MCP tool call (Project 2)

```mermaid
sequenceDiagram
    actor U as User
    participant D as Claude Desktop
    participant S as MCP server (local process)
    participant F as Forecast snapshot
    U->>D: "What LLPs need replacing on DEMO-890433?"
    D->>S: tools/list (once, at start)
    S-->>D: 6 tools + descriptions (all read-only)
    D->>S: call get_llp_status(esn="DEMO-890433")
    S->>S: Validate ESN format + existence
    alt valid
        S->>F: Look up engine
        F-->>S: LLP table
        S-->>D: JSON result
    else invalid
        S-->>D: ToolError: "Unknown ESN… call list_engines"
    end
    D-->>U: Answer built from the tool result
```

## 4. Eval loop (Project 3)

```mermaid
flowchart LR
    S["Snapshot<br/>(default eval date 2026-11-15)"] --> CASES["25 cases<br/>expected answers computed<br/>from the data"]
    CASES --> V1["Variant v1-nocache"]
    CASES --> V2["Variant v2-cache"]
    V1 --> G{"Grade"}
    V2 --> G
    G --> CC["Code checks<br/>right ESN? right month?<br/>forbidden text?"]
    G --> J["Claude-as-judge<br/>refused properly?<br/>stayed grounded?"]
    CC --> R["Report<br/>pass rate · by category<br/>latency · cost · cache hits"]
    J --> R
    R -->|"change prompt, rerun"| V2
```

## Design decisions

| Decision | Why | Rejected alternative |
|---|---|---|
| Code calculates, Claude explains | Dates and costs must be exact and repeatable | Letting the LLM do arithmetic: can be wrong, can't be audited |
| Whole fleet in the prompt (app) | 20 engines fit in context: simple and fast | RAG / vector search: unnecessary at this size |
| MCP tools (Desktop) | Scales to 1,000s of engines; Claude fetches only what it needs | Dumping a big fleet into every prompt: cost and context limits |
| Prompt caching on the fleet context | Same context every question → cheaper and faster repeat questions | No caching: full input price on every question |
| Read-only tools + input validation | The AI can look but never change data | Write tools: need approvals, auth and an audit trail first |
| `ToolError` for bad input | Model sees a helpful message and retries correctly | Raw exceptions: leak internals, confuse the model |
| Code checks + Claude judge | Code is exact for facts; the judge handles "did it refuse well?" | Judge only: slower and less strict on facts |
| Fixed plan date in evals | Same ground truth every run → fair before/after comparison | Today's date: results drift daily |
| Streaming answers | First words appear quickly, so it feels fast | Waiting for the full answer |
| Synthetic fleet + public NASA data | Safe to publish; no client or HAL/IAF data | Real data: confidentiality risk |

## Cost and latency levers (interview favourite)

- **Cost:** prompt caching, a smaller model for simple questions (routing), `max_tokens` limits, fewer tokens per tool result.
- **Latency:** streaming, precomputed forecasts, caching, a smaller model, running independent tool calls in parallel.
- **Quality vs cost:** run the evals on the cheaper model. If the pass rate holds, switch to it.

## What changes in production (say this in interviews)

Real data feeds (engine condition monitoring, back-to-birth LLP records, shop quotes) · authentication on the MCP server (OAuth) · audit logs of every AI answer · evals run automatically on every prompt or model change · human approval before any write action.

See [reliability updates](05-reliability.md) for the current four-way evaluation, snapshot refresh, scenario sharing and deployment checks.
