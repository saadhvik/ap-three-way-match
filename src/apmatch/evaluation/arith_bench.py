"""Benchmark for arithmetic checks and digit repair, on simulated OCR errors."""

from __future__ import annotations

import numpy as np

from apmatch.arith import _top_values, from_document, reconcile


def benchmark_repair(docs: list[dict], labels: dict[str, dict], seed: int = 3, p_error: float = 0.02) -> dict:
    """OCR errors are injected per field at rate p_error on invoices that genuinely add up; vendor
    arithmetic-error invoices are read with no OCR error, so any 'repair' of them is a false repair."""
    rng = np.random.default_rng(seed)
    res = {
        "ocr": {
            "docs": 0,
            "with_error": 0,
            "caught": 0,
            "repaired_correctly": 0,
            "repaired_wrongly": 0,
            "clean_flagged": 0,
            "money_moving": 0,
            "money_moving_caught": 0,
        },
        "vendor_error": {"docs": 0, "flagged": 0, "false_repairs": 0, "consistent": 0},
    }
    for d in docs:
        lab = labels[d["doc_id"]]
        truth = _top_values(from_document(d))
        if lab["exception"] == "arithmetic_error":
            r = reconcile(from_document(d))
            v = res["vendor_error"]
            v["docs"] += 1
            v[{"flagged": "flagged", "repaired": "false_repairs", "consistent": "consistent"}[r.status]] += 1
            continue
        inv = from_document(d, rng, p_error)
        read = _top_values(inv)
        has_err = read != truth
        moves_money = has_err and _moves_money(read, truth)
        r = reconcile(inv)
        o = res["ocr"]
        o["docs"] += 1
        o["with_error"] += has_err
        o["money_moving"] += moves_money
        if has_err and r.status != "consistent":
            o["caught"] += 1
            o["money_moving_caught"] += moves_money
        if r.status == "repaired":
            o["repaired_correctly" if r.values == truth else "repaired_wrongly"] += 1
        if not has_err and r.status != "consistent":
            o["clean_flagged"] += 1
    o, v = res["ocr"], res["vendor_error"]
    res["summary"] = {
        "ocr_error_catch_rate": round(o["caught"] / max(1, o["with_error"]), 4),
        "money_moving_ocr_error_catch_rate": round(o["money_moving_caught"] / max(1, o["money_moving"]), 4),
        "ocr_error_repair_rate": round(o["repaired_correctly"] / max(1, o["with_error"]), 4),
        "wrong_repairs": o["repaired_wrongly"],
        "vendor_error_flag_rate": round(v["flagged"] / max(1, v["docs"]), 4),
        "vendor_error_false_repair_rate": round(v["false_repairs"] / max(1, v["docs"]), 4),
    }
    return res


def _moves_money(read: dict, truth: dict) -> bool:
    """True if the misread changes any printed amount, or any line's qty x price by a cent or more.
    A unit-price misread in the fourth decimal that moves the line by under a cent is not counted."""
    if {k: v for k, v in read.items() if k != "lines"} != {k: v for k, v in truth.items() if k != "lines"}:
        return True
    for a, b in zip(read["lines"], truth["lines"], strict=True):
        if a["qty"] != b["qty"] or a["amount_cents"] != b["amount_cents"]:
            return True
        if abs(a["qty"] * a["unit_price_e4"] - b["qty"] * b["unit_price_e4"]) >= 100:
            return True
    return False
