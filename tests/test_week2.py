"""Week 2: arithmetic checks and digit repair, extraction scoring, rules baseline."""

from __future__ import annotations

import json

import numpy as np
import pytest

from apmatch.arith import NumInvoice, NumLine, exact, from_document, reconcile
from apmatch.baseline_rules import extract
from apmatch.extraction import gold_from_document, score
from apmatch.generate import generate
from apmatch.render import render_document


@pytest.fixture(scope="module")
def docs(tmp_path_factory) -> list[dict]:
    out = tmp_path_factory.mktemp("gen2")
    generate(out, scale=0.05)
    return [json.loads(x) for x in (out / "documents" / "invoices.jsonl").read_text(encoding="utf-8").splitlines()]


def _clean(docs):
    return [d for d in docs if sum(ln["amount_cents"] for ln in d["lines"]) == d["subtotal_cents"]]


def test_consistent_invoice_passes(docs):
    d = _clean(docs)[0]
    assert reconcile(from_document(d)).status == "consistent"


def test_single_misread_is_repaired_to_the_printed_value():
    # 10 x 21.40 = 214.00; OCR read the amount as 274.00 (1 -> 7), with 214.00 as second choice.
    inv = NumInvoice(
        lines=[NumLine(exact(10), exact(214_000), [(27_400, 0.6), (21_400, 0.35)])],
        subtotal_cents=exact(21_400),
        charges_cents=[],
        tax_cents=exact(1_669),
        total_cents=exact(23_069),
    )
    r = reconcile(inv)
    assert r.status == "repaired"
    assert r.changed == ["lines[0].amount_cents"]
    assert r.values["lines"][0]["amount_cents"] == 21_400


def test_vendor_arithmetic_error_is_flagged_not_repaired():
    # The vendor printed 241.00 for 10 x 21.40. No OCR alternatives: this must never be "fixed".
    inv = NumInvoice(
        lines=[NumLine(exact(10), exact(214_000), exact(24_100))],
        subtotal_cents=exact(24_100),
        charges_cents=[],
        tax_cents=exact(1_880),
        total_cents=exact(25_980),
    )
    assert reconcile(inv).status == "flagged"


def test_repair_respects_change_budget():
    inv = NumInvoice(
        lines=[NumLine([(11, 0.6), (10, 0.4)], [(274_000, 0.6), (214_000, 0.4)], [(27_400, 0.6), (21_400, 0.4)])],
        subtotal_cents=exact(21_400),
        charges_cents=[],
        tax_cents=exact(0),
        total_cents=exact(21_400),
    )
    assert reconcile(inv, max_changes=2).status == "flagged"
    assert reconcile(inv, max_changes=3).status == "repaired"


def test_simulated_ocr_is_seeded(docs):
    d = _clean(docs)[0]
    a = from_document(d, np.random.default_rng(5), 0.3)
    b = from_document(d, np.random.default_rng(5), 0.3)
    assert a == b


def test_score_perfect_and_empty(docs):
    golds = {d["doc_id"]: gold_from_document(d) for d in docs[:20]}
    s = score(golds, golds)
    assert s["header_accuracy_mean"] == 1.0 and s["line_f1"] == 1.0 and s["doc_exact"] == 1.0
    s0 = score({}, golds)
    assert s0["line_f1"] == 0.0 and s0["doc_exact"] == 0.0


def test_score_counts_a_wrong_amount_as_a_wrong_line(docs):
    d = next(x for x in docs if len(x["lines"]) >= 2)
    g = gold_from_document(d)
    p = json.loads(json.dumps(g))
    p["lines"][0]["amount_cents"] += 1
    s = score({d["doc_id"]: p}, {d["doc_id"]: g})
    n = len(g["lines"])
    assert s["line_recall"] == round((n - 1) / n, 4)
    assert s["doc_exact"] == 0.0


def test_rules_baseline_reads_clean_renders(docs):
    """On clean renders with exact text, the baseline should read nearly everything. A drop here means a
    renderer change broke it, or the baseline regressed."""
    sample = docs[:30]
    preds, golds = {}, {}
    for i, d in enumerate(sample):
        pages = render_document(d, i % 20)
        preds[d["doc_id"]] = extract([[{"text": w["text"], "box": w["box"]} for w in pg.words] for pg in pages])
        golds[d["doc_id"]] = gold_from_document(d)
    s = score(preds, golds)
    assert s["header_accuracy_mean"] >= 0.95, s
    assert s["line_f1"] >= 0.95, s


def test_windows_ocr_reads_a_rendered_page(docs, tmp_path):
    pytest.importorskip("winrt.windows.media.ocr")
    from apmatch.ocr import read_pages

    d = next(x for x in docs if x["lines"])
    pg = render_document(d, 0)[0]
    path = tmp_path / "p.png"
    pg.img.save(path)
    words = read_pages([path])[0]
    text = {w["text"] for w in words}
    assert d["remit_account"] in text
    for w in words:
        x0, y0, x1, y1 = w["box"]
        assert 0 <= x0 < x1 and 0 <= y0 < y1


def test_align_and_decode_round_trip_on_rendered_words(docs):
    """Rendered words aligned to themselves keep their labels, and decoding them recovers the invoice."""
    from apmatch.tokens import align, decode

    preds, golds = {}, {}
    for i, d in enumerate(docs[:25]):
        pages = []
        for pg in render_document(d, i % 20):
            ws = [{"text": w["text"], "box": w["box"]} for w in pg.words]
            labs = align(ws, pg.words)
            assert labs == [w["label"] for w in pg.words]
            pages.append([{**w, "label": lab} for w, lab in zip(ws, labs, strict=True)])
        preds[d["doc_id"]] = decode(pages)
        golds[d["doc_id"]] = gold_from_document(d)
    s = score(preds, golds)
    assert s["header_accuracy_mean"] >= 0.97, s
    assert s["line_f1"] >= 0.97, s


def test_line_score_ignoring_uom(docs):
    d = next(x for x in docs if x["lines"])
    g = gold_from_document(d)
    p = json.loads(json.dumps(g))
    for ln in p["lines"]:
        ln["uom"] = None
    s = score({d["doc_id"]: p}, {d["doc_id"]: g})
    assert s["line_f1"] == 0.0 and s["line_f1_ignoring_uom"] == 1.0
