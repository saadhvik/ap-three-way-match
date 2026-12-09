"""Write the synthetic ERP world, the invoice documents and the quarantined labels.

    uv run apmatch generate            # full world into data/generated
    uv run apmatch generate --scale 0.1 --out /tmp/x

Same seed and scale -> byte-identical files. MANIFEST.sha256 lists every file's hash.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from apmatch.catalogue import build_catalogue
from apmatch.erp import (
    SITES,
    STREAM_START,
    build_bank_accounts,
    build_purchase_orders,
    build_vendors,
    vendor_part_number,
)
from apmatch.invoices import build_documents

SEED = 20261208
DEFAULT_OUT = Path("data/generated")


def _write_csv(path: Path, rows: list[dict], cols: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n", extrasaction="raise")
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in cols})


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="\n", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n")


def generate(out: Path = DEFAULT_OUT, seed: int = SEED, scale: float = 1.0) -> dict:
    rng = np.random.default_rng(seed)
    skus = build_catalogue(seed)
    sku_map = {s.sku_id: s for s in skus}
    vendors = build_vendors(rng, skus, n=max(30, int(300 * scale)))
    bank = build_bank_accounts(rng, vendors)
    pos = build_purchase_orders(rng, vendors, sku_map)
    docs, labels, meta = build_documents(rng, vendors, sku_map, pos, bank)

    erp, truth = out / "erp", out / "truth"
    _write_csv(
        erp / "catalogue.csv",
        [
            {
                "sku_id": s.sku_id,
                "category": s.attrs["category"],
                "family": s.family,
                "description": s.description,
                "base_uom": s.base_uom,
                "default_uom": s.uoms[0][0],
                "base_price_e4": s.base_price_e4,
            }
            for s in skus
        ],
        [
            "sku_id",
            "category",
            "family",
            "description",
            "base_uom",
            "default_uom",
            "base_price_e4",
        ],
    )
    _write_csv(
        erp / "catalogue_uoms.csv",
        [
            {"sku_id": s.sku_id, "uom": u, "base_qty": q}
            for s in skus
            for u, q in dict(((s.base_uom, 1), *s.uoms)).items()
        ],
        ["sku_id", "uom", "base_qty"],
    )
    _write_csv(
        erp / "sites.csv",
        [dict(zip(["site_id", "name", "city", "state", "tax_rate_bp"], s, strict=True)) for s in SITES],
        ["site_id", "name", "city", "state", "tax_rate_bp"],
    )
    _write_csv(
        erp / "vendors.csv",
        [
            {
                "vendor_id": v.vendor_id,
                "name": v.name,
                "city": v.city,
                "state": v.state,
                "terms": v.terms,
                "categories": ";".join(v.categories),
                "created": v.created.isoformat(),
                "status": "active",
            }
            for v in vendors
        ],
        [
            "vendor_id",
            "name",
            "city",
            "state",
            "terms",
            "categories",
            "created",
            "status",
        ],
    )
    _write_csv(
        erp / "vendor_items.csv",
        [
            {
                "vendor_id": v.vendor_id,
                "sku_id": s,
                "vendor_part": vendor_part_number(v, s),
            }
            for v in vendors
            for s in v.items
        ],
        ["vendor_id", "sku_id", "vendor_part"],
    )
    _write_csv(
        erp / "vendor_bank_accounts.csv",
        bank,
        [
            "vendor_id",
            "account_id",
            "bank_name",
            "routing_number",
            "account_number",
            "valid_from",
            "valid_to",
        ],
    )
    po_rows, pol_rows, grn_rows, grnl_rows = [], [], [], []
    grn_seq = 700000
    for po in pos:
        po_rows.append(
            {
                "po_number": po.po_number,
                "vendor_id": po.vendor_id,
                "site_id": po.site_id,
                "po_date": po.po_date.isoformat(),
                "freight_terms": po.freight_terms,
                "freight_allowance_cents": po.freight_allowance_cents,
                "tax_exempt": int(po.tax_exempt),
                "status": "closed"
                if len(po.receipts) and sum(sum(q.values()) for _, q in po.receipts) == sum(ln.qty for ln in po.lines)
                else "short_closed",
            }
        )
        for ln in po.lines:
            pol_rows.append(
                {
                    "po_number": po.po_number,
                    "line_no": ln.line_no,
                    "sku_id": ln.sku_id,
                    "uom": ln.uom,
                    "qty": ln.qty,
                    "unit_price_e4": ln.unit_price_e4,
                }
            )
        for rdate, qtys in po.receipts:
            grn_seq += 1
            grn_rows.append(
                {
                    "grn_number": f"GR-{grn_seq}",
                    "po_number": po.po_number,
                    "received_date": rdate.isoformat(),
                    "site_id": po.site_id,
                }
            )
            for line_no, q in sorted(qtys.items()):
                grnl_rows.append(
                    {
                        "grn_number": f"GR-{grn_seq}",
                        "po_line_no": line_no,
                        "qty_received": q,
                    }
                )
    _write_csv(erp / "purchase_orders.csv", po_rows, list(po_rows[0]))
    _write_csv(erp / "po_lines.csv", pol_rows, list(pol_rows[0]))
    _write_csv(erp / "goods_receipts.csv", grn_rows, list(grn_rows[0]))
    _write_csv(erp / "grn_lines.csv", grnl_rows, list(grnl_rows[0]))

    # Payment history: invoices that arrived before the stream started and were correct got paid on the due date.
    vend_by_name = {v.name: v.vendor_id for v in vendors}
    acct_by = {(a["vendor_id"], a["routing_number"], a["account_number"]): a["account_id"] for a in bank}
    pay_rows = []
    for doc, lab, m in zip(docs, labels, meta, strict=True):
        if m["period"] == "history" and lab["auto_approvable"]:
            vid = vend_by_name[doc["vendor_name"]]
            pay_rows.append(
                {
                    "payment_id": f"PAY-{len(pay_rows) + 1:06d}",
                    "vendor_id": vid,
                    "invoice_number": doc["invoice_number"],
                    "invoice_date": doc["invoice_date"],
                    "amount_cents": doc["total_cents"],
                    "paid_date": doc["due_date"],
                    "account_id": acct_by[(vid, doc["remit_routing"], doc["remit_account"])],
                }
            )
    _write_csv(erp / "payments.csv", pay_rows, list(pay_rows[0]))

    _write_jsonl(out / "documents" / "invoices.jsonl", docs)
    _write_csv(
        out / "meta" / "doc_index.csv",
        meta,
        ["doc_id", "template_id", "split", "arrival_ts", "period"],
    )
    _write_csv(truth / "labels.csv", labels, list(labels[0]))

    manifest = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.sha256":
            manifest.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out).as_posix()}")
    (out / "MANIFEST.sha256").write_text("\n".join(manifest) + "\n", encoding="utf-8", newline="\n")
    return {
        "skus": len(skus),
        "vendors": len(vendors),
        "pos": len(pos),
        "grns": len(grn_rows),
        "docs": len(docs),
        "stream_start": STREAM_START.isoformat(),
    }
