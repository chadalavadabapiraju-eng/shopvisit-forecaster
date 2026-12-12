"""Exercise the actual local MCP subprocess and protocol, with synthetic data only."""
import json
import sys
import unittest
from pathlib import Path
from mcp import Client, StdioServerParameters

ROOT=Path(__file__).resolve().parents[1]

class MCPTransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_six_tools_and_invalid_esn_over_stdio(self):
        parameters=StdioServerParameters(command=sys.executable,
            args=["-B",str(ROOT/"mcp_server/server.py")],cwd=ROOT,
            env={"SVF_HEALTH_SOURCE":"synthetic","SVF_PLAN_DATE":"2026-11-15","SVF_SCENARIO_FILE":""})
        async with Client(parameters,read_timeout_seconds=30) as client:
            tools=await client.list_tools()
            self.assertEqual(len(tools.tools),6)
            for tool in tools.tools:
                self.assertTrue(tool.annotations.model_dump(by_alias=True)["readOnlyHint"])
            result=await client.call_tool("get_fleet_summary",{})
            self.assertFalse(result.is_error)
            payload=json.loads(next(b.text for b in result.content if b.type=="text"))
            self.assertEqual(payload["engines"],20)
            result=await client.call_tool("list_engines",{})
            self.assertFalse(result.is_error)
            rows=result.structured_content["result"]
            self.assertEqual(len(rows),20)
            esn=rows[0]["esn"]
            for tool,args in [("get_engine_forecast",{"esn":esn}),
                              ("get_llp_status",{"esn":esn}),
                              ("find_engines_due",{"start_date":"2026-11-15","end_date":"2027-11-15"}),
                              ("get_spare_shortfalls",{})]:
                with self.subTest(tool=tool):
                    result=await client.call_tool(tool,args)
                    self.assertFalse(result.is_error)
                    json.loads(next(b.text for b in result.content if b.type=="text"))
            rejected=await client.call_tool("get_engine_forecast",{"esn":"DEMO-123456"})
            self.assertTrue(rejected.is_error)
            self.assertIn("Unknown ESN",str(rejected.content))

if __name__=="__main__":unittest.main()
