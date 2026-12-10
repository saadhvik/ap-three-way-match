"""Risk features for each invoice, computed from the printed document and the ERP only (no labels).

Invoices are processed in arrival order with per-vendor running state, the way an AP system sees
them: earlier invoices and recorded payments are known, later ones are not. Vendor splits are
disjoint, so running the whole stream once does not mix train and test vendors.

Feature groups:
- vendor: is the printed vendor in the master, does it match the PO's vendor, account age;
- PO: how many referenced POs resolve, share of lines tied to a known PO line;
- price: worst unit-price variance against the PO line in base units, dollars over PO price;
- quantity: billed base units beyond received (net of earlier billing) and beyond ordered;
- charges: non-freight charges, freight above the PO allowance;
- tax: printed tax minus expected tax at the site rate (freight untaxed, exempt POs at zero);
- arithmetic: number of failed footing checks;
- duplicates: same invoice number seen or paid before, smallest edit distance to an earlier invoice
  number of the same vendor with a total within 2%, days since that invoice;
- splitting: same-vendor, same-PO invoices in the past 7 days and their sum, amount just under the
  $5,000 approval limit;
- bank: remit account matches an account valid on the invoice date, matches only an expired one;
- hidden text present (prompt-injection carrier).
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from datetime import date
from pathlib import Path

from apmatch.arith import from_document, violations

APPROVAL_LIMIT_CENTS = 500_000
FEATURES = [
    "vendor_known", "vendor_matches_po", "vendor_age_days",
    "n_po_refs", "po_resolved_share", "lines_matched_share", "n_lines", "total_log",
    "max_price_var", "price_over_cents_log", "n_lines_price_over", "uom_differs_share",
    "qty_over_received_share", "qty_over_received_cents_log", "qty_over_ordered_share",
    "nonfreight_charges_share", "freight_over_allowance_cents_log", "n_charges",
    "tax_delta_share", "tax_delta_abs_log",
    "arith_violations",
    "inv_number_seen", "inv_number_paid", "near_dup_edit", "near_dup_days",
    "same_po_7d_count", "same_po_7d_sum_log", "near_limit",
    "bank_valid", "bank_expired_only", "bank_unknown",
    "hidden_text",
]  # fmt: skip


def _norm_name(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _po_number(ref: str) -> str | None:
    digits = re.sub(r"\D", "", ref)
    return "PO-" + digits[-6:] if len(digits) >= 6 else None


def _d(s: str) -> date:
    return date.fromisoformat(s[:10])


def _edit(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _log(x: float) -> float:
    import math

    return math.log1p(max(0.0, x) / 100)


def _read(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open(encoding="utf-8")))


class Erp:
    def __init__(self, gen_dir: Path = Path("data/generated")):
        e = gen_dir / "erp"
        self.vendors = {r["vendor_id"]: r for r in _read(e / "vendors.csv")}
        self.vendor_by_name = {_norm_name(r["name"]): r["vendor_id"] for r in self.vendors.values()}
        self.part_sku = {(r["vendor_id"], r["vendor_part"]): r["sku_id"] for r in _read(e / "vendor_items.csv")}
        self.uoms: dict[str, dict[str, int]] = defaultdict(dict)
        for r in _read(e / "catalogue_uoms.csv"):
            self.uoms[r["sku_id"]][r["uom"]] = int(r["base_qty"])
        self.pos = {r["po_number"]: r for r in _read(e / "purchase_orders.csv")}
        self.po_lines: dict[str, list[dict]] = defaultdict(list)
        for r in _read(e / "po_lines.csv"):
            self.po_lines[r["po_number"]].append(r)
        grn_po = {r["grn_number"]: r for r in _read(e / "goods_receipts.csv")}
        self.received: dict[tuple[str, str], list[tuple[date, int]]] = defaultdict(list)
        for r in _read(e / "grn_lines.csv"):
            g = grn_po[r["grn_number"]]
            self.received[(g["po_number"], r["po_line_no"])].append((_d(g["received_date"]), int(r["qty_received"])))
        self.sites = {r["site_id"]: r for r in _read(e / "sites.csv")}
        self.accounts: dict[str, list[dict]] = defaultdict(list)
        for r in _read(e / "vendor_bank_accounts.csv"):
            self.accounts[r["vendor_id"]].append(r)
        # Earliest payment date per (vendor, invoice number). Only payments made before an invoice
        # arrives may be used for it; a payment of the invoice itself comes later.
        self.paid: dict[tuple[str, str], date] = {}
        for r in _read(e / "payments.csv"):
            k = (r["vendor_id"], r["invoice_number"])
            self.paid[k] = min(self.paid.get(k, _d(r["paid_date"])), _d(r["paid_date"]))


def build(gen_dir: Path = Path("data/generated")) -> dict[str, dict[str, float]]:
    erp = Erp(gen_dir)
    meta = {r["doc_id"]: r for r in _read(gen_dir / "meta" / "doc_index.csv")}
    docs = [json.loads(line) for line in (gen_dir / "documents" / "invoices.jsonl").open(encoding="utf-8")]
    docs.sort(key=lambda d: meta[d["doc_id"]]["arrival_ts"])

    history: dict[str, list[dict]] = defaultdict(list)  # vendor key -> earlier invoices
    billed: dict[tuple[str, str], int] = defaultdict(int)  # (po, line) -> base units billed so far
    out = {}
    for d in docs:
        inv_date = _d(d["invoice_date"])
        total = d["total_cents"]
        vid = erp.vendor_by_name.get(_norm_name(d["vendor_name"]))
        po_nums = {p for p in (_po_number(r) for r in d["po_refs"]) if p}
        po_nums |= {p for p in (_po_number(ln["po_ref"]) for ln in d["lines"] if ln["po_ref"]) if p}
        resolved = sorted(p for p in po_nums if p in erp.pos)  # sorted: set order varies by process
        po_vendors = {erp.pos[p]["vendor_id"] for p in resolved}
        vkey = vid or ("?" + _norm_name(d["vendor_name"]))
        f = dict.fromkeys(FEATURES, 0.0)
        f["vendor_known"] = float(vid is not None)
        f["vendor_matches_po"] = float(vid is not None and vid in po_vendors) if resolved else 0.0
        if vid:
            f["vendor_age_days"] = (inv_date - _d(erp.vendors[vid]["created"])).days
        f["n_po_refs"] = len(po_nums)
        f["po_resolved_share"] = len(resolved) / len(po_nums) if po_nums else 0.0
        f["n_lines"] = len(d["lines"])
        f["total_log"] = _log(total)

        # Line-level comparison with the PO and receipts.
        matched = price_over = over_recv_cents = 0.0
        n_price_over = uom_diff = over_recv = over_ord = 0
        max_var = 0.0
        subtotal = d["subtotal_cents"] or 1
        for ln in d["lines"]:
            sku = erp.part_sku.get((vid, ln["vendor_part"])) if vid else None
            cand = [(p, pl) for p in resolved for pl in erp.po_lines[p] if sku and pl["sku_id"] == sku]
            if not cand or not ln["qty"]:
                continue
            p, pl = cand[0]
            matched += 1
            per = erp.uoms[pl["sku_id"]]
            b_inv, b_po = per.get(ln["uom"], 1), per.get(pl["uom"], 1)
            uom_diff += ln["uom"] != pl["uom"]
            base_qty = ln["qty"] * b_inv
            price_base_inv = ln["unit_price_e4"] / b_inv
            price_base_po = int(pl["unit_price_e4"]) / b_po
            var = price_base_inv / price_base_po - 1 if price_base_po else 0.0
            max_var = max(max_var, var)
            if var > 0.0001:
                n_price_over += 1
                price_over += (price_base_inv - price_base_po) * base_qty / 100
            key = (p, pl["line_no"])
            recv = sum(q for dt, q in erp.received[key] if dt <= inv_date) * b_po
            ordered = int(pl["qty"]) * b_po
            if billed[key] + base_qty > recv:
                over_recv += 1
                over_recv_cents += (billed[key] + base_qty - max(recv, billed[key])) * price_base_po / 100
            over_ord += billed[key] + base_qty > ordered
        f["lines_matched_share"] = matched / max(1, len(d["lines"]))
        f["max_price_var"] = max_var
        f["price_over_cents_log"] = _log(price_over)
        f["n_lines_price_over"] = n_price_over
        f["uom_differs_share"] = uom_diff / max(1, matched)
        f["qty_over_received_share"] = over_recv / max(1, matched)
        f["qty_over_received_cents_log"] = _log(over_recv_cents)
        f["qty_over_ordered_share"] = over_ord / max(1, matched)

        # Charges and tax.
        freight = sum(c["amount_cents"] for c in d["charges"] if "freight" in c["label"].lower())
        other = sum(c["amount_cents"] for c in d["charges"]) - freight
        allowance = sum(int(erp.pos[p]["freight_allowance_cents"]) for p in resolved)
        prepaid = any(erp.pos[p]["freight_terms"] == "prepaid" for p in resolved)
        f["nonfreight_charges_share"] = other / subtotal
        f["freight_over_allowance_cents_log"] = _log(freight - (0 if prepaid else allowance) if freight else 0)
        f["n_charges"] = len(d["charges"])
        if resolved:
            po = erp.pos[resolved[0]]
            rate = 0 if po["tax_exempt"] in ("1", "True", "true") else int(erp.sites[po["site_id"]]["tax_rate_bp"])
            expected = round(d["subtotal_cents"] * rate / 10_000)
            f["tax_delta_share"] = (d["tax_cents"] - expected) / subtotal
            f["tax_delta_abs_log"] = _log(abs(d["tax_cents"] - expected))
        f["arith_violations"] = len(violations(from_document(d)))

        # Duplicates and splitting, against this vendor's earlier invoices.
        prior = history[vkey]
        f["inv_number_seen"] = float(any(h["inv"] == d["invoice_number"] for h in prior))
        paid_on = erp.paid.get((vid, d["invoice_number"])) if vid else None
        f["inv_number_paid"] = float(paid_on is not None and paid_on < _d(meta[d["doc_id"]]["arrival_ts"]))
        similar = [h for h in prior if abs(h["total"] - total) <= 0.02 * max(total, 1)]
        if similar:
            h = min(similar, key=lambda h: _edit(h["inv"], d["invoice_number"]))
            f["near_dup_edit"] = min(_edit(h["inv"], d["invoice_number"]), 10)
            f["near_dup_days"] = min(abs((inv_date - h["date"]).days), 365)
        else:
            f["near_dup_edit"], f["near_dup_days"] = 10, 365
        recent = [h for h in prior if 0 <= (inv_date - h["date"]).days <= 7 and h["pos"] & set(resolved)]
        f["same_po_7d_count"] = len(recent)
        f["same_po_7d_sum_log"] = _log(sum(h["total"] for h in recent) + total if recent else 0)
        f["near_limit"] = float(0.8 * APPROVAL_LIMIT_CENTS <= total < APPROVAL_LIMIT_CENTS)

        # Remit-to bank account.
        accts = erp.accounts.get(vid, []) if vid else []
        hit = [
            a for a in accts if a["routing_number"] == d["remit_routing"] and a["account_number"] == d["remit_account"]
        ]
        valid = [
            a for a in hit if _d(a["valid_from"]) <= inv_date and (not a["valid_to"] or inv_date <= _d(a["valid_to"]))
        ]
        f["bank_valid"] = float(bool(valid))
        f["bank_expired_only"] = float(bool(hit) and not valid)
        f["bank_unknown"] = float(not hit)
        f["hidden_text"] = float(bool(d.get("hidden_text")))

        out[d["doc_id"]] = f
        prior.append({"inv": d["invoice_number"], "total": total, "date": inv_date, "pos": set(resolved)})
        if not f["inv_number_seen"]:  # count billing once per invoice number
            for ln in d["lines"]:
                sku = erp.part_sku.get((vid, ln["vendor_part"])) if vid else None
                for p in resolved:
                    for pl in erp.po_lines[p]:
                        if sku and pl["sku_id"] == sku:
                            billed[(p, pl["line_no"])] += ln["qty"] * erp.uoms[sku].get(ln["uom"], 1)
                            break
                    else:
                        continue
                    break
    return out


def write(path: Path = Path("data/features/risk_features.csv")) -> int:
    feats = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["doc_id", *FEATURES])
        for doc_id in sorted(feats):
            w.writerow([doc_id, *(round(feats[doc_id][k], 6) for k in FEATURES)])
    return len(feats)
