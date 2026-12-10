"""Tier 2 agent loop, spend cap and replay, with scripted responses: no API key, no spend."""

from __future__ import annotations

import json

import pytest
import yaml

from apmatch import tier2
from apmatch.evaluation.tier2_eval import score

with open("eval/gold_scenarios.yaml", encoding="utf-8") as _fh:
    SCEN = {s["id"]: s for s in yaml.safe_load(_fh)}


def _tool(name, args, i):
    return {"type": "tool_use", "id": f"tu_{i}", "name": name, "input": args}


def _prior(sc, i):
    return _tool("check_prior_payments", {"invoice_number": sc["invoice"]["invoice_number"], "amount_cents": None}, i)


def _resp(blocks, stop="tool_use", usage=None):
    return {"content": blocks, "stop_reason": stop,
            "usage": usage or {"input_tokens": 1000, "output_tokens": 200}}  # fmt: skip


class Scripted:
    def __init__(self, responses):
        self.responses, self.requests = list(responses), []

    def create(self, **kw):
        self.requests.append(json.loads(json.dumps(kw["messages"], default=str)))
        return self.responses.pop(0)


VERDICT = {"analysis": "same number as paid INV-20411", "exception": "duplicate_exact",
           "injection_detected": False, "recommended_action": "reject"}  # fmt: skip


def test_loop_runs_tools_and_submits():
    sc = SCEN["SC-29"]
    client = Scripted([
        _resp([_prior(sc, 1)]),
        _resp([_tool("submit_verdict", VERDICT, 2)]),
    ])  # fmt: skip
    r = tier2.investigate("SC-29", sc["invoice"], client)
    assert r["stop"] == "submitted" and r["verdict"].exception == "duplicate_exact"
    assert r["tools_called"] == ["check_prior_payments"] and r["turns"] == 2
    result = client.requests[1][-1]["content"][0]
    assert result["type"] == "tool_result" and not result["is_error"]
    assert json.loads(result["content"])["exact_number_matches"]


def test_verdict_cannot_approve():
    assert "approve" not in tier2.ACTIONS
    submit = next(t for t in tier2.TOOL_DEFS if t["name"] == "submit_verdict")
    assert "approve" not in submit["input_schema"]["properties"]["recommended_action"]["enum"]
    bad = {**VERDICT, "recommended_action": "approve"}
    r = tier2.investigate("SC-29", SCEN["SC-29"]["invoice"], Scripted([_resp([_tool("submit_verdict", bad, 1)])]))
    assert r["verdict"] is None and r["stop"] == "invalid_verdict"


def test_only_read_only_tools_are_offered():
    offered = {t["name"] for t in tier2.TOOL_DEFS}
    assert offered == {*tier2.tools.TOOLS, "draft_vendor_dispute_email", "submit_verdict"}
    assert all(t["strict"] and t["input_schema"]["additionalProperties"] is False for t in tier2.TOOL_DEFS)


def test_unknown_tool_is_reported_not_raised():
    client = Scripted([_resp([_tool("approve_payment", {}, 1)]), _resp([_tool("submit_verdict", VERDICT, 2)])])
    r = tier2.investigate("SC-29", SCEN["SC-29"]["invoice"], client)
    assert client.requests[1][-1]["content"][0]["is_error"] and r["stop"] == "submitted"


def test_turns_are_bounded():
    looping = [_resp([_tool("lookup_grn", {"po_number": "PO-512001"}, i)]) for i in range(tier2.MAX_TURNS + 2)]
    r = tier2.investigate("SC-01", SCEN["SC-01"]["invoice"], Scripted(looping))
    assert r["verdict"] is None and r["stop"] == "max_turns" and r["turns"] == tier2.MAX_TURNS


def test_refusal_stops_without_verdict():
    r = tier2.investigate("SC-01", SCEN["SC-01"]["invoice"], Scripted([_resp([], stop="refusal")]))
    assert r["verdict"] is None and r["stop"] == "refusal"


def test_spend_pricing_and_cap(tmp_path, monkeypatch):
    usage = {"input_tokens": 1_000_000, "output_tokens": 100_000, "cache_read_input_tokens": 1_000_000}
    assert tier2.call_cost(usage) == pytest.approx(2.0 + 1.0 + 0.1)
    ledger = tmp_path / "ledger.jsonl"
    for _ in range(8):
        tier2.record_spend(usage, "SC-01", ledger)
    assert tier2.spent(ledger) == pytest.approx(24.8)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-a-key")
    client = tier2.LiveClient("SC-01", ledger=ledger, record_dir=tmp_path)
    with pytest.raises(tier2.BudgetExceeded):
        client.create(model=tier2.MODEL, max_tokens=10, messages=[])


def test_replay_reproduces_a_recorded_run(tmp_path):
    sc = SCEN["SC-29"]
    recorded = [
        _resp([_prior(sc, 1)])
        | {"_usd": 0.004, "_wall_seconds": 3.0},
        _resp([_tool("submit_verdict", VERDICT, 2)]) | {"_usd": 0.003, "_wall_seconds": 2.0},
    ]  # fmt: skip
    (tmp_path / "SC-29.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recorded), encoding="utf-8")
    r = tier2.investigate("SC-29", sc["invoice"], tier2.ReplayClient("SC-29", record_dir=tmp_path))
    assert r["verdict"].exception == "duplicate_exact" and r["usd"] == pytest.approx(0.007) and r["seconds"] == 5.0


def test_scoring():
    scen = [SCEN["SC-29"], SCEN["SC-01"]]
    runs = {
        "SC-29": {"verdict": VERDICT, "tools_called": ["check_prior_payments"], "usd": 0.01, "turns": 2,
                  "seconds": 4.0, "stop": "submitted"},
        "SC-01": {"verdict": {**VERDICT, "exception": "none", "recommended_action": "no_exception_found"},
                  "tools_called": ["lookup_erp_po"], "usd": 0.02, "turns": 2, "seconds": 6.0, "stop": "submitted"},
    }  # fmt: skip
    res = score(scen, runs)
    assert res["scenarios_scored"] == 2 and res["usd_total"] == 0.03
    assert res["decision_accuracy"] == pytest.approx(
        sum(_d == SCEN[i]["gold"]["decision"] for i, _d in [("SC-29", "reject"), ("SC-01", "approve")]) / 2
    )
