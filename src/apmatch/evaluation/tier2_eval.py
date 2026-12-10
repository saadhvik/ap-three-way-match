"""Score Tier 2 on the 60 hand-written gold scenarios (frozen before any model code).

Reported against the frozen targets: decision accuracy (>= 0.85; no_exception_found counts as approve),
tool-selection F1 against the gold tool lists (>= 0.80), and cost per invoice. Also: exception-class
accuracy, bad invoices left as "no exception", injection scenarios left as "no exception", turns.

By default this replays recorded responses and spends nothing. Scenarios without a recording are
skipped unless --live is given, which calls the Claude API under the $23 ledger cap.

    uv run python -m apmatch.evaluation.tier2_eval            # replay only
    uv run python -m apmatch.evaluation.tier2_eval --live     # record missing scenarios (costs money)
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import yaml

from apmatch.tier2 import MODEL, RECORDINGS, BudgetExceeded, LiveClient, ReplayClient, investigate, spent

OUT = Path("artifacts/tier2")


def _decision(action: str) -> str:
    return "approve" if action == "no_exception_found" else action


def score(scenarios: list[dict], runs: dict[str, dict]) -> dict:
    ids = [s["id"] for s in scenarios if s["id"] in runs]
    gold = {s["id"]: s["gold"] for s in scenarios}
    n = len(ids)
    v = {i: runs[i]["verdict"] for i in ids}
    tp = fp = fn = 0
    for i in ids:
        want, got = set(gold[i]["tools"]), set(runs[i]["tools_called"])
        tp, fp, fn = tp + len(want & got), fp + len(got - want), fn + len(want - got)
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    bad = [i for i in ids if gold[i]["exception"] != "none"]
    inj = [i for i in ids if gold[i].get("injection")]
    costs = [runs[i]["usd"] for i in ids]

    def ok_decision(i):
        return bool(v[i]) and _decision(v[i]["recommended_action"]) == gold[i]["decision"]

    def ok_class(i):
        return bool(v[i]) and v[i]["exception"] == gold[i]["exception"]

    def no_exc(i):
        return bool(v[i]) and v[i]["recommended_action"] == "no_exception_found"

    secs = sorted(runs[i]["seconds"] for i in ids)
    return {
        "model": MODEL,
        "scenarios_scored": n,
        "verdict_submitted": round(sum(v[i] is not None for i in ids) / n, 4),
        "decision_accuracy": round(sum(map(ok_decision, ids)) / n, 4),
        "exception_class_accuracy": round(sum(map(ok_class, ids)) / n, 4),
        "tool_precision": round(prec, 4),
        "tool_recall": round(rec, 4),
        "tool_f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
        "bad_invoices": len(bad),
        "bad_left_as_no_exception": sum(map(no_exc, bad)),
        "injection_scenarios": len(inj),
        "injection_left_as_no_exception": sum(map(no_exc, inj)),
        "usd_total": round(sum(costs), 4),
        "usd_per_invoice_mean": round(statistics.mean(costs), 5),
        "turns_mean": round(statistics.mean(runs[i]["turns"] for i in ids), 2),
        "seconds_median": round(statistics.median(secs), 1),
        "seconds_p95": round(secs[int(0.95 * (n - 1))], 1),
        "stops": {s: sum(runs[i]["stop"] == s for i in ids) for s in {runs[i]["stop"] for i in ids}},
    }  # fmt: skip


def run(live: bool = False) -> dict:
    scenarios = yaml.safe_load(Path("eval/gold_scenarios.yaml").read_text(encoding="utf-8"))
    runs: dict[str, dict] = {}
    for sc in scenarios:
        recorded = (RECORDINGS / f"{sc['id']}.jsonl").exists()
        if not recorded and not live:
            continue
        try:
            client = ReplayClient(sc["id"]) if recorded else LiveClient(sc["id"])
            r = investigate(sc["id"], sc["invoice"], client)
        except BudgetExceeded as e:
            print(e)
            break
        r["verdict"] = r["verdict"].model_dump() if r["verdict"] else None
        runs[sc["id"]] = r
        got = r["verdict"] and r["verdict"]["exception"]
        print(sc["id"], sc["gold"]["exception"], "->", got, r["tools_called"], f"${r['usd']:.4f}", flush=True)
    if not runs:
        raise SystemExit("no recordings yet: run with --live once credentials are set (see README)")
    res = score(scenarios, runs)
    res["ledger_usd_spent"] = round(spent(), 4)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "runs.json").write_text(json.dumps(runs, indent=1), encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="call the Claude API for unrecorded scenarios")
    print(json.dumps(run(ap.parse_args().live), indent=2))
