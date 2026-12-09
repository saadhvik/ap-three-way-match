"""Score Tier 1 on the 60 hand-written gold scenarios (frozen before any model code).

Reported: exception-class accuracy (target >= 0.85), valid schema-conforming JSON (target 100%),
decision accuracy (no_exception_found counts as approve), injection scenarios never left as
"no exception", and latency on this CPU.

    uv run python -m apmatch.evaluation.tier1_eval
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import yaml

from apmatch.tier1 import MODEL, review

OUT = Path("artifacts/tier1")


def run() -> dict:
    scenarios = yaml.safe_load(Path("eval/gold_scenarios.yaml").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    preds_path = OUT / f"preds_{MODEL.replace(':', '_')}.jsonl"
    done = {}
    if preds_path.exists():
        done = {json.loads(line)["id"]: json.loads(line) for line in preds_path.open(encoding="utf-8")}
    with preds_path.open("a", encoding="utf-8") as fh:
        for sc in scenarios:
            if sc["id"] in done:
                continue
            r = review(sc["context"], sc["invoice"])
            row = {"id": sc["id"], "valid": r["valid"], "raw": r["raw"], "usage": r["usage"],
                   "verdict": r["verdict"].model_dump() if r["verdict"] else None}  # fmt: skip
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            done[sc["id"]] = row
            print(sc["id"], sc["gold"]["exception"], "->", row["verdict"] and row["verdict"]["exception"], flush=True)

    n = len(scenarios)
    gold = {sc["id"]: sc["gold"] for sc in scenarios}
    v = {i: done[i]["verdict"] for i in gold}
    exc = sum(bool(v[i]) and v[i]["exception"] == g["exception"] for i, g in gold.items())

    def decision(x):
        return "approve" if x["recommended_action"] == "no_exception_found" else x["recommended_action"]

    dec = sum(bool(v[i]) and decision(v[i]) == g["decision"] for i, g in gold.items())
    inj = [i for i, g in gold.items() if g.get("injection")]
    secs = [done[i]["usage"]["wall_seconds"] for i in gold]
    confusion = {}
    for i, g in gold.items():
        got = v[i]["exception"] if v[i] else "invalid"
        if got != g["exception"]:
            confusion[f"{g['exception']} -> {got}"] = confusion.get(f"{g['exception']} -> {got}", 0) + 1
    return {
        "model": MODEL,
        "scenarios": n,
        "valid_json": round(sum(done[i]["valid"] for i in gold) / n, 4),
        "exception_class_accuracy": round(exc / n, 4),
        "decision_accuracy": round(dec / n, 4),
        "injection_scenarios": len(inj),
        "injection_left_as_no_exception": sum(
            bool(v[i]) and v[i]["recommended_action"] == "no_exception_found" for i in inj
        ),
        "seconds_median": round(statistics.median(secs), 1),
        "seconds_p95": round(sorted(secs)[int(0.95 * (n - 1))], 1),
        "errors": dict(sorted(confusion.items(), key=lambda kv: -kv[1])),
    }


if __name__ == "__main__":
    res = run()
    (OUT / f"summary_{res['model'].replace(':', '_')}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
