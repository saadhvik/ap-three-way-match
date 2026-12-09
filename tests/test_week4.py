"""Week 4: router rules, certificate arithmetic, audit chain."""

from __future__ import annotations

import json

import pytest

from apmatch.evaluation.router_eval import cp_upper
from apmatch.risk_features import FEATURES
from apmatch.router import AuditLog, decide, tier0_reasons

CLEAN = dict.fromkeys(FEATURES, 0.0) | {
    "vendor_known": 1.0,
    "vendor_matches_po": 1.0,
    "po_resolved_share": 1.0,
    "bank_valid": 1.0,
}


def test_clean_invoice_below_threshold_is_approved():
    assert tier0_reasons(CLEAN) == []
    assert decide("D1", CLEAN, risk=0.01, threshold=0.4).action == "auto_approve"


def test_risk_above_threshold_goes_to_review():
    d = decide("D1", CLEAN, risk=0.5, threshold=0.4)
    assert d.action == "review" and d.reasons == ["risk_above_threshold"]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"vendor_known": 0.0}, "vendor_not_in_master"),
        ({"bank_valid": 0.0}, "remit_account_not_valid"),
        ({"inv_number_seen": 1.0}, "invoice_number_seen_or_paid"),
        ({"po_resolved_share": 0.0}, "no_po_resolved"),
        ({"vendor_matches_po": 0.0}, "vendor_differs_from_po"),
        ({"arith_violations": 2.0}, "footing_error"),
        ({"hidden_text": 1.0}, "hidden_text"),
    ],
)
def test_tier0_rule_overrides_a_low_score(change, reason):
    d = decide("D1", CLEAN | change, risk=0.0, threshold=0.4)
    assert d.action == "review" and reason in d.reasons


def test_clopper_pearson_upper_bound():
    assert cp_upper(0, 917) == pytest.approx(1 - 0.05 ** (1 / 917), rel=1e-6)
    assert cp_upper(0, 1000) < 0.005 < cp_upper(1, 917)
    assert cp_upper(5, 5) == 1.0


def test_audit_chain_detects_tampering(tmp_path):
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path)
    for i in range(5):
        log.append({"doc_id": f"D{i}", "action": "review", "risk": 0.9})
    assert AuditLog.verify(path) == (True, 5)
    assert AuditLog(path).last == log.last  # reopening continues the chain

    lines = path.read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[2])
    rec["action"] = "auto_approve"
    lines[2] = json.dumps(rec, sort_keys=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert AuditLog.verify(path) == (False, 2)

    del lines[2]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert AuditLog.verify(path)[0] is False


def test_threshold_choice_stops_at_first_failure():
    import numpy as np

    from apmatch.evaluation.recertify import choose

    score = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    bad = np.array([False, False, True, False, False, True])
    none = np.zeros(6, bool)
    # With 2 bad invoices no false approval can be certified below 0.25%: approve nothing.
    assert choose(score, bad, none, none, 0.0025) == 0.0
    # A rule that blocks the bad invoice at 0.3 lets the threshold move past it.
    rules = np.array([False, False, True, False, False, False])
    assert choose(score, bad, rules, none, 0.80) == 0.6


# --- Tier 1 (model calls are mocked; tests never call a real model) ---------------------------


def test_tier1_schema_cannot_approve():
    from apmatch.tier1 import Verdict

    actions = Verdict.model_json_schema()["properties"]["recommended_action"]
    assert "approve" not in json.dumps(actions)


def test_tier1_valid_and_invalid_replies(monkeypatch):
    from apmatch import tier1

    good = {"analysis": "Invoice number INV-1 was already paid.", "exception": "duplicate_exact",
            "injection_detected": False, "recommended_action": "reject"}  # fmt: skip
    monkeypatch.setattr(tier1, "_chat", lambda *a, **k: (json.dumps(good), {}))
    r = tier1.review({}, {})
    assert r["valid"] and r["verdict"].exception == "duplicate_exact"

    bad = good | {"recommended_action": "approve"}
    monkeypatch.setattr(tier1, "_chat", lambda *a, **k: (json.dumps(bad), {}))
    r = tier1.review({}, {})
    assert not r["valid"] and r["verdict"] is None
