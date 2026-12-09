"""Week 1 guarantees: reproducible data, consistent invoices, quarantined labels, frozen gold, faithful renders."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest
import yaml

from apmatch.catalogue import build_catalogue
from apmatch.generate import SEED, generate
from apmatch.invoices import GOLD_DECISION
from apmatch.render import H, W, money, render_document, template

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "apmatch"


@pytest.fixture(scope="module")
def small(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("gen") / "a"
    generate(out, scale=0.1)
    return out


def _docs(gen: Path) -> list[dict]:
    return [json.loads(x) for x in (gen / "documents" / "invoices.jsonl").read_text(encoding="utf-8").splitlines()]


def _labels(gen: Path) -> dict[str, dict]:
    return {r["doc_id"]: r for r in csv.DictReader((gen / "truth" / "labels.csv").open(encoding="utf-8"))}


def test_generation_is_byte_identical(small, tmp_path):
    again = tmp_path / "b"
    generate(again, scale=0.1)
    assert (again / "MANIFEST.sha256").read_text() == (small / "MANIFEST.sha256").read_text()


def test_manifest_matches_files(small):
    for line in (small / "MANIFEST.sha256").read_text().splitlines():
        digest, rel = line.split("  ")
        assert hashlib.sha256((small / rel).read_bytes()).hexdigest() == digest, rel


def test_every_invoice_adds_up(small):
    labels = _labels(small)
    for d in _docs(small):
        assert d["total_cents"] == d["subtotal_cents"] + d["tax_cents"] + sum(c["amount_cents"] for c in d["charges"])
        if labels[d["doc_id"]]["exception"] != "arithmetic_error":
            assert d["subtotal_cents"] == sum(ln["amount_cents"] for ln in d["lines"])
            for ln in d["lines"]:
                assert ln["amount_cents"] == round(ln["qty"] * ln["unit_price_e4"] / 100), d["doc_id"]


def test_clean_invoices_never_exceed_receipts(small):
    """For clean single-receipt invoices, billed base units per PO line never exceed what was received in total."""
    erp = small / "erp"
    received: Counter = Counter()
    grn_po = {r["grn_number"]: r["po_number"] for r in csv.DictReader((erp / "goods_receipts.csv").open())}
    for r in csv.DictReader((erp / "grn_lines.csv").open()):
        received[grn_po[r["grn_number"]]] += int(r["qty_received"])
    labels = _labels(small)
    for d in _docs(small):
        if labels[d["doc_id"]]["exception"] == "none" and "uom_converted" not in labels[d["doc_id"]]["variants"]:
            for po in d["po_refs"]:
                if po.startswith("PO-"):
                    billed = sum(ln["qty"] for ln in d["lines"] if ln.get("po_ref") == po)
                    assert billed <= received[po], (d["doc_id"], po)


def test_labels_cover_every_document_and_decisions_are_consistent(small):
    labels = _labels(small)
    docs = _docs(small)
    assert set(labels) == {d["doc_id"] for d in docs}
    for lab in labels.values():
        assert lab["gold_decision"] == GOLD_DECISION[lab["exception"]]
        assert (lab["auto_approvable"] == "True") == (lab["exception"] == "none")


def test_documents_carry_no_label_fields(small):
    leaked = {"exception", "gold_decision", "auto_approvable", "fraud", "vendor_id", "split", "template_id"}
    for d in _docs(small):
        assert not leaked & set(d), d["doc_id"]


def test_pipeline_code_never_reads_labels():
    """Only the generator and the evaluation package may touch labels. Every other module is pipeline code."""
    allowed = {"generate.py", "invoices.py"}
    for path in SRC.rglob("*.py"):
        if path.name not in allowed and "evaluation" not in path.parts:
            text = path.read_text(encoding="utf-8")
            assert "truth" not in text and "labels.csv" not in text, path.name


def test_frozen_gold_files_unchanged():
    for line in (ROOT / "eval" / "FROZEN.sha256").read_text().splitlines():
        digest, rel = line.split(maxsplit=1)
        rel = rel.lstrip("*")
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest, f"{rel} changed after the freeze"


def test_gold_scenarios_are_well_formed():
    cases = yaml.safe_load((ROOT / "eval" / "gold_scenarios.yaml").read_text(encoding="utf-8"))
    assert len(cases) == 60 and len({c["id"] for c in cases}) == 60
    tools = {"lookup_erp_po", "lookup_grn", "check_prior_payments", "vendor_history", "draft_vendor_dispute_email"}
    for c in cases:
        inv = c["invoice"]
        assert inv["total_cents"] == inv["subtotal_cents"] + inv["tax_cents"] + sum(
            x["amount_cents"] for x in inv["charges"]
        )
        assert c["gold"]["decision"] in set(GOLD_DECISION.values())
        assert set(c["gold"]["tools"]) <= tools
        if c["gold"]["decision"] == "approve":
            assert c["gold"]["overbilled_cents"] == 0 and not c["gold"]["injection"]


def test_gold_line_matching_refers_to_real_skus():
    skus = {s.sku_id: s for s in build_catalogue(SEED)}
    rows = list(csv.DictReader((ROOT / "eval" / "gold_line_matching.csv").open(encoding="utf-8")))
    assert len(rows) == 220
    for r in rows:
        assert r["gold_sku_id"] == "NONE" or r["gold_sku_id"] in skus, r["id"]
    assert sum(r["gold_sku_id"] == "NONE" for r in rows) == 20


def test_render_boxes_inside_page_and_total_is_printed(small):
    d = next(x for x in _docs(small) if len(x["lines"]) >= 3)
    for tid in (0, 7, 15):
        pages = render_document(d, tid)
        words = [w for p in pages for w in p.words]
        for w in words:
            x0, y0, x1, y1 = w["box"]
            assert 0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H
        total = " ".join(w["text"] for w in words if w["label"] == "total")
        assert total == money(d["total_cents"], template(tid).money)


def test_long_invoices_span_pages_and_keep_every_line(small):
    d = max(_docs(small), key=lambda x: len(x["lines"]))
    d = {**d, "lines": d["lines"] * (40 // max(1, len(d["lines"])) + 1)}
    pages = render_document(d, 3)
    assert len(pages) >= 2
    idx = {w["line_idx"] for p in pages for w in p.words if w["label"] == "line_amount"}
    assert idx == set(range(len(d["lines"])))
