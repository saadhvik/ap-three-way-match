"""Read-only ERP tools for the Tier 2 agent, as plain functions over a data store.

`apmatch.mcp_server` serves these over MCP. Keeping them as plain functions lets the tests and the
offline replay call them directly.

The store behind them is one gold scenario's ERP context (eval/gold_scenarios.yaml). Each scenario is
a small, self-contained ERP: one vendor master record (or none, for shell-vendor cases), its POs and
receipts, and the vendor's earlier invoices. A scenario's POs belong to that scenario's vendor, or to
V9001 when the context names no vendor. `foreign_pos` are POs that exist but belong to another vendor.

No tool writes anything. `draft_vendor_dispute_email` returns text and sends nothing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from apmatch.risk_features import _edit, _po_number

SCENARIOS = Path("eval/gold_scenarios.yaml")
DEFAULT_VENDOR = "V9001"


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


@dataclass
class ScenarioStore:
    context: dict

    @classmethod
    def load(cls, scenario_id: str, path: Path = SCENARIOS) -> ScenarioStore:
        for sc in yaml.safe_load(path.read_text(encoding="utf-8")):
            if sc["id"] == scenario_id:
                return cls(sc["context"])  # the invoice and the gold answer are not part of the store
        raise KeyError(scenario_id)

    @property
    def vendor(self) -> dict | None:
        return self.context.get("vendor")

    def po_owner(self) -> str:
        return (self.vendor or {}).get("vendor_id", DEFAULT_VENDOR)


def lookup_erp_po(store: ScenarioStore, po_number: str) -> dict:
    """Purchase order header and lines. Accepts printed variants such as 'PO 512001' or '512001'."""
    po = _po_number(po_number)
    if po is None:
        return {"found": False, "po_number": po_number, "note": "not a recognisable PO number"}
    for p in store.context.get("pos", []):
        if p["po_number"] == po:
            return {"found": True, "vendor_id": store.po_owner(), **p}
    for p in store.context.get("foreign_pos", []):
        if p["po_number"] == po:
            return {"found": True, "po_number": po, "vendor_id": p["vendor_id"], "note": "PO belongs to another vendor"}
    return {"found": False, "po_number": po}


def lookup_grn(store: ScenarioStore, po_number: str) -> dict:
    """Goods receipts recorded against a PO, with the total received per PO line."""
    po = _po_number(po_number)
    receipts = [r for r in store.context.get("receipts", []) if r["po_number"] == po]
    totals: dict[int, int] = {}
    for r in receipts:
        for ln in r["lines"]:
            totals[ln["po_line_no"]] = totals.get(ln["po_line_no"], 0) + ln["qty"]
    return {"po_number": po, "receipts": receipts, "received_by_po_line": totals}


def check_prior_payments(store: ScenarioStore, invoice_number: str, amount_cents: int | None = None) -> dict:
    """This vendor's earlier invoices: exact number matches, near matches (edit distance <= 3 on the
    normalised number) and same-amount invoices, each with its paid status."""
    target = _norm(invoice_number)
    exact, near, same_amount = [], [], []
    for inv in store.context.get("prior_invoices", []):
        n = _norm(inv["invoice_number"])
        if n == target and inv["invoice_number"] == invoice_number:
            exact.append(inv)
        elif _edit(n, target) <= 3:
            near.append(inv | {"edit_distance_normalised": _edit(n, target)})
        if amount_cents is not None and inv["amount_cents"] == amount_cents and inv not in exact:
            same_amount.append(inv)
    return {"exact_number_matches": exact, "near_number_matches": near, "same_amount": same_amount,
            "prior_invoice_count": len(store.context.get("prior_invoices", []))}  # fmt: skip


def vendor_history(store: ScenarioStore, vendor_name: str | None = None) -> dict:
    """Vendor master record (bank accounts with validity dates, creation date) and earlier invoices.
    With a name, also says whether that name matches the master record exactly."""
    v = store.vendor
    out: dict = {"vendor_master": v, "prior_invoices": store.context.get("prior_invoices", [])}
    if vendor_name is not None:
        out["name_matches_master"] = bool(v) and _norm(vendor_name) == _norm(v["name"])
        if not v:
            out["note"] = f"no vendor master record found for {vendor_name!r}"
    return out


def draft_vendor_dispute_email(
    vendor_name: str, invoice_number: str, issue: str, amount_cents: int | None = None
) -> dict:
    """Draft (never send) a short dispute email to the vendor."""
    amount = f" of ${amount_cents / 100:,.2f}" if amount_cents else ""
    body = (
        f"Hello {vendor_name} accounts receivable,\n\n"
        f"We are holding invoice {invoice_number}{amount}: {issue}. "
        "Please send a corrected invoice or a credit note referencing this invoice number.\n\n"
        "Accounts Payable"
    )
    return {"sent": False, "subject": f"Invoice {invoice_number}: correction needed", "body": body}


TOOLS = {
    "lookup_erp_po": lookup_erp_po,
    "lookup_grn": lookup_grn,
    "check_prior_payments": check_prior_payments,
    "vendor_history": vendor_history,
}
