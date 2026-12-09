"""MCP server exposing the read-only ERP tools (apmatch.tools) for one gold scenario.

    APM_SCENARIO=SC-01 uv run python -m apmatch.mcp_server        # stdio transport

Every tool is marked read-only and idempotent. The dispute-email tool only drafts text.
"""

from __future__ import annotations

import os

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from apmatch import tools
from apmatch.tools import ScenarioStore

READ_ONLY = ToolAnnotations(readOnlyHint=True, idempotentHint=True, destructiveHint=False, openWorldHint=False)


def build(scenario_id: str) -> MCPServer:
    store = ScenarioStore.load(scenario_id)
    server = MCPServer(name="apmatch-erp", instructions="Read-only ERP lookups for accounts-payable review.")

    @server.tool(annotations=READ_ONLY)
    def lookup_erp_po(po_number: str) -> dict:
        """Purchase order header (vendor, date, tax rate, tax exemption, freight allowance) and lines
        (item, unit, quantity, unit price in dollars x 10^4, base units per unit). Accepts printed
        variants of the PO number."""
        return tools.lookup_erp_po(store, po_number)

    @server.tool(annotations=READ_ONLY)
    def lookup_grn(po_number: str) -> dict:
        """Goods receipts against a PO and the total quantity received per PO line."""
        return tools.lookup_grn(store, po_number)

    @server.tool(annotations=READ_ONLY)
    def check_prior_payments(invoice_number: str, amount_cents: int | None = None) -> dict:
        """This vendor's earlier invoices matching the invoice number exactly or nearly, or the same
        amount, with whether each was paid."""
        return tools.check_prior_payments(store, invoice_number, amount_cents)

    @server.tool(annotations=READ_ONLY)
    def vendor_history(vendor_name: str | None = None) -> dict:
        """Vendor master record (bank accounts with validity dates) and the vendor's earlier invoices,
        including earlier unit prices where recorded."""
        return tools.vendor_history(store, vendor_name)

    @server.tool(annotations=READ_ONLY)
    def draft_vendor_dispute_email(
        vendor_name: str, invoice_number: str, issue: str, amount_cents: int | None = None
    ) -> dict:
        """Draft a dispute email to the vendor. Returns the draft; nothing is sent."""
        return tools.draft_vendor_dispute_email(vendor_name, invoice_number, issue, amount_cents)

    return server


if __name__ == "__main__":
    build(os.environ.get("APM_SCENARIO", "SC-01")).run("stdio")
