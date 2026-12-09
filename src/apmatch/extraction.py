"""Extraction target schema and scoring.

Every extractor (rules, LayoutLMv3, a VLM) returns the same dict:

    {"vendor_name", "invoice_number", "invoice_date", "due_date",      # strings, dates as YYYY-MM-DD
     "po_refs": [str], "subtotal_cents", "tax_cents", "total_cents",    # ints
     "charges_cents": [int], "remit_routing", "remit_account",
     "lines": [{"description", "qty", "uom", "unit_price_e4", "amount_cents"}]}

The target is what is *printed*, not what is true in the ERP: a misprinted PO number is extracted
as printed and resolved later. Missing values are None (or empty lists).

Scores:
- header field accuracy: exact match after light normalisation (case, spaces, punctuation in names);
- line items: a predicted line is correct only if qty, UoM, unit price and amount all match a gold
  line exactly (multiset match). Precision, recall and F1 are micro-averaged over all lines;
- line items ignoring UoM: the same, without the unit. Windows OCR drops many short unit words
  ("EA", "RL") in narrow columns, so this separates OCR misses from extractor mistakes;
- document exact: every header field and every line correct.
"""

from __future__ import annotations

import re
from collections import Counter

HEADER_FIELDS = (
    "vendor_name",
    "invoice_number",
    "invoice_date",
    "due_date",
    "po_refs",
    "subtotal_cents",
    "tax_cents",
    "total_cents",
    "charges_cents",
    "remit_routing",
    "remit_account",
)


def gold_from_document(doc: dict) -> dict:
    """The printed values of a generated invoice, in the extraction schema."""
    return {
        "vendor_name": doc["vendor_name"],
        "invoice_number": doc["invoice_number"],
        "invoice_date": doc["invoice_date"],
        "due_date": doc["due_date"],
        "po_refs": list(doc["po_refs"]),
        "subtotal_cents": doc["subtotal_cents"],
        "tax_cents": doc["tax_cents"],
        "total_cents": doc["total_cents"],
        "charges_cents": [c["amount_cents"] for c in doc["charges"]],
        "remit_routing": doc["remit_routing"],
        "remit_account": doc["remit_account"],
        "lines": [
            {
                "description": ln["description"],
                "qty": ln["qty"],
                "uom": ln["uom"],
                "unit_price_e4": ln["unit_price_e4"],
                "amount_cents": ln["amount_cents"],
            }
            for ln in doc["lines"]
        ],
    }


def _norm(field: str, v):
    if v is None:
        return None
    if field == "vendor_name":
        return re.sub(r"[^A-Z0-9]+", " ", str(v).upper()).strip()
    if field in ("invoice_number", "remit_routing", "remit_account"):
        return re.sub(r"\s+", "", str(v).upper())
    if field == "po_refs":
        return tuple(sorted(re.sub(r"\s+", "", p.upper()) for p in v))
    if field == "charges_cents":
        return tuple(sorted(v))
    return v


def _line_key(ln: dict) -> tuple:
    return (ln.get("qty"), str(ln.get("uom") or "").upper(), ln.get("unit_price_e4"), ln.get("amount_cents"))


def score(preds: dict[str, dict], golds: dict[str, dict]) -> dict:
    """preds and golds are keyed by doc_id. A doc missing from preds counts as all-wrong."""
    field_ok = Counter()
    tp = n_pred = n_gold = tp_nu = 0
    doc_exact = 0
    for doc_id, g in golds.items():
        p = preds.get(doc_id) or {}
        all_ok = True
        for f in HEADER_FIELDS:
            ok = _norm(f, p.get(f)) == _norm(f, g[f])
            field_ok[f] += ok
            all_ok &= ok
        pk = Counter(_line_key(x) for x in p.get("lines") or [])
        gk = Counter(_line_key(x) for x in g["lines"])
        hit = sum((pk & gk).values())
        nu = lambda k: (k[0], k[2], k[3])  # noqa: E731
        tp_nu += sum((Counter(nu(k) for k in pk.elements()) & Counter(nu(k) for k in gk.elements())).values())
        tp += hit
        n_pred += sum(pk.values())
        n_gold += sum(gk.values())
        doc_exact += all_ok and hit == sum(gk.values()) == sum(pk.values())
    n = max(1, len(golds))
    prec = tp / max(1, n_pred)
    rec = tp / max(1, n_gold)
    return {
        "docs": len(golds),
        "header_accuracy": {f: round(field_ok[f] / n, 4) for f in HEADER_FIELDS},
        "header_accuracy_mean": round(sum(field_ok.values()) / (n * len(HEADER_FIELDS)), 4),
        "line_precision": round(prec, 4),
        "line_recall": round(rec, 4),
        "line_f1": round(2 * prec * rec / max(1e-9, prec + rec), 4),
        "line_f1_ignoring_uom": round(2 * tp_nu / max(1, n_pred + n_gold), 4),
        "doc_exact": round(doc_exact / n, 4),
    }
