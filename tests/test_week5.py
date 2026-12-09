"""Week 5: read-only ERP tools and their MCP server."""

from __future__ import annotations

import asyncio
import json
import os
import sys

from apmatch import tools
from apmatch.tools import ScenarioStore


def test_po_lookup_handles_printed_variants_and_foreign_pos():
    s = ScenarioStore.load("SC-01")
    assert tools.lookup_erp_po(s, "PO 512001")["found"]
    assert tools.lookup_erp_po(s, "512001")["vendor_id"] == "V9001"
    assert not tools.lookup_erp_po(s, "PO-999999")["found"]
    foreign = tools.lookup_erp_po(ScenarioStore.load("SC-42"), "PO-512300")
    assert foreign["found"] and foreign["vendor_id"] != "V9001"


def test_grn_totals():
    r = tools.lookup_grn(ScenarioStore.load("SC-01"), "PO-512001")
    assert r["received_by_po_line"] == {1: 10, 2: 10, 3: 10}


def test_prior_payments_exact_and_near():
    s = ScenarioStore.load("SC-30")
    r = tools.check_prior_payments(s, "INV-20411-1", 38970)
    assert not r["exact_number_matches"] and r["near_number_matches"] and r["same_amount"]
    r = tools.check_prior_payments(ScenarioStore.load("SC-29"), "INV-20411")
    assert r["exact_number_matches"]


def test_vendor_history_flags_unknown_vendor():
    r = tools.vendor_history(ScenarioStore.load("SC-39"), "Apex Global Procurement LLC")
    assert r["vendor_master"] is None and r["name_matches_master"] is False


def test_store_never_holds_the_answer():
    s = ScenarioStore.load("SC-29")
    assert "gold" not in json.dumps(s.context) and "decision" not in s.context


def test_dispute_email_is_only_drafted():
    assert tools.draft_vendor_dispute_email("Acme", "INV-1", "price above PO", 1234)["sent"] is False


def test_mcp_server_over_stdio():
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    async def main():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "apmatch.mcp_server"],
            env={**os.environ, "APM_SCENARIO": "SC-29"},
        )
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            names = {t.name for t in listed.tools}
            assert names == {*tools.TOOLS, "draft_vendor_dispute_email"}
            assert all(t.annotations.read_only_hint for t in listed.tools)
            res = await session.call_tool("check_prior_payments", {"invoice_number": "INV-20411"})
            return json.loads(res.content[0].text)

    out = asyncio.run(main())
    assert out["exact_number_matches"][0]["paid"] in (True, False)
