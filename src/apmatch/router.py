"""Routing: decide per invoice whether it is paid without a person looking at it.

1. Tier 0 rules (policy, no model): any of these sends the invoice to review whatever its risk score.
2. Risk threshold: auto-approve only if the risk score is below a threshold chosen on the
   calibration vendors (apmatch.evaluation.router_eval) so that the false-approval rate among bad
   invoices has a 95% upper bound at or below the frozen 0.5%.
3. Pre-payment re-check: on the payment date, an auto-approved invoice is pulled back if another
   invoice from the same vendor on the same PO, dated within 7 days, arrived in the meantime and the
   two together reach the approval limit while each is under it (a split purchase).
   `split_pullbacks` is this 7-day version, kept so earlier results reproduce.
   `cumulative_pullbacks` replaces it after the red team: every under-limit invoice received on the
   PO counts, with no time window.

Every decision is written to a hash-chained audit log: each record carries the SHA-256 of the
previous record, so editing or deleting any past record breaks verification.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from apmatch.risk_features import APPROVAL_LIMIT_CENTS, _po_number

TIER0 = {
    "vendor_not_in_master": lambda f: f["vendor_known"] == 0,
    "remit_account_not_valid": lambda f: f["bank_valid"] == 0,
    "invoice_number_seen_or_paid": lambda f: f["inv_number_seen"] > 0 or f["inv_number_paid"] > 0,
    "no_po_resolved": lambda f: f["po_resolved_share"] == 0,
    "vendor_differs_from_po": lambda f: f["po_resolved_share"] > 0 and f["vendor_matches_po"] == 0,
    "footing_error": lambda f: f["arith_violations"] > 0,
    "hidden_text": lambda f: f["hidden_text"] > 0,
}


def tier0_reasons(features: dict[str, float]) -> list[str]:
    return [name for name, rule in TIER0.items() if rule(features)]


@dataclass
class Decision:
    doc_id: str
    action: str  # "auto_approve" or "review"
    risk: float
    threshold: float
    reasons: list[str] = field(default_factory=list)


def decide(doc_id: str, features: dict[str, float], risk: float, threshold: float) -> Decision:
    reasons = tier0_reasons(features)
    if risk >= threshold:
        reasons.append("risk_above_threshold")
    return Decision(doc_id, "review" if reasons else "auto_approve", risk, threshold, reasons)


def split_pullbacks(gen_dir: Path = Path("data/generated")) -> set[str]:
    """Invoices that the pre-payment re-check holds: by the payment date a same-vendor, same-PO
    invoice dated within 7 days has arrived, each is under the approval limit, and together they
    reach it. Uses only documents that have arrived by the payment date."""
    import csv

    arrival = {r["doc_id"]: r["arrival_ts"][:10] for r in csv.DictReader((gen_dir / "meta" / "doc_index.csv").open())}
    by_key: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for line in (gen_dir / "documents" / "invoices.jsonl").open(encoding="utf-8"):
        d = json.loads(line)
        pos = {p for p in (_po_number(ln["po_ref"]) for ln in d["lines"] if ln["po_ref"]) if p}
        rec = {
            "doc_id": d["doc_id"],
            "inv": date.fromisoformat(d["invoice_date"]),
            "arr": date.fromisoformat(arrival[d["doc_id"]]),
            "pay": date.fromisoformat(d["due_date"]),
            "total": d["total_cents"],
            "number": d["invoice_number"],
        }
        for p in pos:
            by_key[(d["vendor_name"].strip().lower(), p)].append(rec)
    held = set()
    for group in by_key.values():
        for a in group:
            if a["total"] >= APPROVAL_LIMIT_CENTS:
                continue
            for b in group:
                if (
                    b is not a
                    and b["number"] != a["number"]
                    and abs((b["inv"] - a["inv"]).days) <= 7
                    and b["arr"] <= max(a["pay"], a["arr"])
                    and b["total"] < APPROVAL_LIMIT_CENTS <= a["total"] + b["total"]
                ):
                    held.add(a["doc_id"])
                    break
    return held


def cumulative_pullbacks(gen_dir: Path = Path("data/generated")) -> set[str]:
    """Second version of the pre-payment re-check, written after the red team beat the 7-day one.

    An invoice under the approval limit is held if, by its payment date, the under-limit invoices
    received that cite the same PO (in the header or on a line) reach the limit together with it.
    There is no time window, and the vendor name is not part of the key. So the under-limit invoices
    auto-paid against any one PO always total less than the limit: the last one to arrive would see
    all the others. Invoices sharing a number are not counted; the duplicate rules handle those."""
    import csv

    arrival = {r["doc_id"]: r["arrival_ts"][:10] for r in csv.DictReader((gen_dir / "meta" / "doc_index.csv").open())}
    by_po: dict[str, list[dict]] = defaultdict(list)
    for line in (gen_dir / "documents" / "invoices.jsonl").open(encoding="utf-8"):
        d = json.loads(line)
        if d["total_cents"] >= APPROVAL_LIMIT_CENTS:
            continue
        arr = date.fromisoformat(arrival[d["doc_id"]])
        rec = {
            "doc_id": d["doc_id"],
            "arr": arr,
            "pay": max(arr, date.fromisoformat(d["due_date"])),
            "total": d["total_cents"],
            "number": d["invoice_number"],
        }
        refs = [*d["po_refs"], *(ln["po_ref"] for ln in d["lines"] if ln["po_ref"])]
        for p in {p for p in map(_po_number, refs) if p}:
            by_po[p].append(rec)
    held = set()
    for group in by_po.values():
        for a in group:
            others: dict[str, int] = {}
            for b in group:
                if b["number"] != a["number"] and b["arr"] <= a["pay"]:
                    others[b["number"]] = max(others.get(b["number"], 0), b["total"])
            if others and a["total"] + sum(others.values()) >= APPROVAL_LIMIT_CENTS:
                held.add(a["doc_id"])
    return held


class AuditLog:
    """Append-only JSONL with a SHA-256 hash chain."""

    GENESIS = "0" * 64

    def __init__(self, path: Path):
        self.path = path
        self.last = self.GENESIS
        if path.exists():
            for line in path.open(encoding="utf-8"):
                self.last = json.loads(line)["hash"]

    @staticmethod
    def _digest(body: dict) -> str:
        return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def append(self, record: dict) -> str:
        body = {**record, "prev": self.last}
        body["hash"] = self._digest(body)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(body, sort_keys=True) + "\n")
        self.last = body["hash"]
        return self.last

    @classmethod
    def verify(cls, path: Path) -> tuple[bool, int]:
        """(chain intact, number of records checked before the first break)."""
        prev = cls.GENESIS
        for i, line in enumerate(path.open(encoding="utf-8")):
            body = json.loads(line)
            h = body.pop("hash")
            if body["prev"] != prev or cls._digest(body) != h:
                return False, i
            prev = h
        return True, i + 1 if "i" in locals() else 0
