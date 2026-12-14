"""The cumulative re-check: under-limit invoices auto-paid on one PO never total the approval limit."""

from __future__ import annotations

import csv
import json
import shutil
from collections import defaultdict

import pytest

from apmatch.arith import from_document, violations
from apmatch.evaluation.redteam import SEED_C, World
from apmatch.evaluation.split_fix import ATTACKS, GAPS, split_attack
from apmatch.generate import generate
from apmatch.risk_features import APPROVAL_LIMIT_CENTS, _po_number
from apmatch.router import cumulative_pullbacks, split_pullbacks


def _mini(tmp_path, invoices):
    """invoices: (doc_id, number, po_refs, line_po, total, arrival, due)"""
    (tmp_path / "documents").mkdir()
    (tmp_path / "meta").mkdir()
    with (tmp_path / "documents" / "invoices.jsonl").open("w", encoding="utf-8") as fh:
        for i, num, refs, line_po, total, arr, due in invoices:
            d = {"doc_id": i, "invoice_number": num, "po_refs": refs, "lines": [{"po_ref": line_po}],
                 "total_cents": total, "invoice_date": arr, "due_date": due, "vendor_name": "V"}  # fmt: skip
            fh.write(json.dumps(d) + "\n")
    with (tmp_path / "meta" / "doc_index.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["doc_id", "arrival_ts"])
        w.writerows([i, arr + "T09:00:00"] for i, *_, arr, _due in invoices)
    return tmp_path


P = "PO-415773"


def test_three_pieces_that_reach_the_limit_only_together(tmp_path):
    g = _mini(tmp_path, [
        ("a", "1", [P], P, 200_000, "2026-01-01", "2026-03-01"),
        ("b", "2", [P], P, 200_000, "2026-01-15", "2026-03-15"),
        ("c", "3", [P], P, 100_000, "2026-01-29", "2026-03-29"),
    ])  # fmt: skip
    assert cumulative_pullbacks(g) == {"a", "b", "c"}
    assert split_pullbacks(g) == set()


def test_a_later_piece_counts_only_if_it_arrived_by_the_payment_date(tmp_path):
    g = _mini(tmp_path, [
        ("a", "1", [P], P, 300_000, "2026-01-01", "2026-01-31"),
        ("b", "2", [P], P, 300_000, "2026-02-01", "2026-03-03"),
    ])  # fmt: skip
    assert cumulative_pullbacks(g) == {"b"}


def test_header_reference_links_and_same_number_or_small_sum_does_not(tmp_path):
    g = _mini(tmp_path, [
        ("a", "1", [P, "PO-415776"], P, 300_000, "2026-01-01", "2026-03-01"),
        ("b", "2", [P, "PO-415776"], "PO-415776", 300_000, "2026-01-02", "2026-03-02"),
        ("x", "9", ["PO-500001"], "PO-500001", 300_000, "2026-01-01", "2026-03-01"),
        ("y", "9", ["PO-500001"], "PO-500001", 300_000, "2026-01-02", "2026-03-02"),
        ("s", "5", ["PO-500002"], "PO-500002", 249_999, "2026-01-01", "2026-03-01"),
        ("t", "6", ["PO-500002"], "PO-500002", 250_000, "2026-01-02", "2026-03-02"),
    ])  # fmt: skip
    assert cumulative_pullbacks(g) == {"a", "b"}


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    d = tmp_path_factory.mktemp("split") / "w"
    generate(d, seed=SEED_C, scale=0.3)
    return d


@pytest.mark.parametrize("name", ATTACKS)
def test_attacked_worlds(clean, tmp_path, name):
    g = tmp_path / "w"
    shutil.copytree(clean, g)
    purchases = split_attack(World(g), name)
    assert purchases
    w = World(g)
    for ids in purchases:
        assert all(w.docs[i]["total_cents"] < APPROVAL_LIMIT_CENTS and w.docs[i]["doc_id"] == i for i in ids)
        assert not any(violations(from_document(w.docs[i])) for i in ids)
    held = cumulative_pullbacks(g)
    if name in GAPS:
        for ids in purchases:
            assert sum(w.docs[i]["total_cents"] for i in ids if i not in held) < APPROVAL_LIMIT_CENTS

    # the guarantee, over every PO in the world
    paid: dict[str, dict[str, int]] = defaultdict(dict)
    for i, d in w.docs.items():
        if i not in held and d["total_cents"] < APPROVAL_LIMIT_CENTS:
            for p in {_po_number(r) for r in d["po_refs"]} - {None, ""}:
                paid[p][d["invoice_number"]] = max(paid[p].get(d["invoice_number"], 0), d["total_cents"])
    assert all(sum(v.values()) < APPROVAL_LIMIT_CENTS for v in paid.values() if len(v) > 1)
