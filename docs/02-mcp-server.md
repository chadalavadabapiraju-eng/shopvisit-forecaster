> Public release: the app defaults to authored synthetic health fixtures. NASA data and
> NASA-trained models are optional local research inputs and are not distributed.
> See [data provenance](../DATA_PROVENANCE.md) and the [quick workflow](QUICKSTART.md).

# 02 · MCP server

## In one line
Lets Claude Desktop (or any AI agent) **look up** the fleet forecast itself, through 6 read-only tools.

## MCP from basics
- **Problem:** every AI app used to need custom code to connect to every system (ERP, database, files).
- **MCP (Model Context Protocol)** is a standard plug, like USB for AI. Build a server once, and any MCP client (Claude Desktop, Claude Code, other agents) can use it.
- A server offers **tools** (functions the AI can call), **resources** (data to read) and **prompts** (templates). We use tools.
- **Flow:** the client asks "what tools do you have?" → the model picks one → the client calls it → the server returns JSON → the model answers.

## Our 6 tools (`mcp_server/server.py`)

| Tool | Use |
|---|---|
| `get_fleet_summary` | Big picture: counts, budget, next removal |
| `list_engines` | All ESNs, soonest first |
| `get_engine_forecast(esn)` | Everything about one engine |
| `get_llp_status(esn)` | Its parts and which to replace |
| `find_engines_due(start, end)` | Engines due in a date range + total cost |
| `get_spare_shortfalls()` | When we run out of spare engines |

## Guardrails built in
- **Read-only:** tools are marked `readOnlyHint`, and none can change data.
- **Input validation:** the ESN format is checked, unknown ESNs are rejected, dates must be valid, ranges are capped at 10 years.
- **Safe errors:** bad input raises `ToolError` with a helpful message ("call list_engines"), so the model can correct itself. Real crashes return only a generic error, and details stay in server logs.
- **Small results:** compact JSON keeps tokens (and cost) low.

## Connect to Claude Desktop (Windows)
1. Claude Desktop → **Settings → Developer → Edit Config**. This opens `claude_desktop_config.json`.
2. Add this, with **your** paths:

```json
{
  "mcpServers": {
    "shop-visit-forecaster": {
      "command": "C:\\path\\to\\shopvisit-forecaster\\.venv\\Scripts\\python.exe",
      "args": ["C:\\path\\to\\shopvisit-forecaster\\mcp_server\\server.py"]
    }
  }
}
```

3. Fully quit and restart Claude Desktop. The tools appear in the chat's tools menu.
4. Try: *"Using the shop visit forecaster, which engines are due in 2028 and which LLPs need replacing on the first one?"*

**Optional:** test without Claude using the MCP Inspector (needs Node.js): `npx @modelcontextprotocol/inspector .venv\Scripts\python.exe mcp_server\server.py`

## Interview questions
1. *MCP vs normal tool use in the API?* → Same idea (the model calls functions). MCP makes the tools **reusable across clients** via a standard protocol.
2. *Why tools instead of putting all data in the prompt?* → At 5,000 engines the data won't fit and would cost a lot per question. Tools fetch only what's needed.
3. *How would you secure it for a real airline?* → Remote HTTP transport with OAuth, per-user permissions, rate limits, audit logging, and keeping it read-only until write actions have human approval.
4. *What if the model calls the tool wrongly?* → Validation plus a helpful `ToolError` message: the model retries correctly.
