"""Score line-item matchers on eval/gold_line_matching.csv (200 positives, 20 deliberate non-matches).

A matcher returns, per line, (sku_id or None, confidence in [0, 1], base_qty_per_unit or None).
Reported:
- top1: share of the 200 positives whose top SKU is right (ignoring abstention);
- abstain-aware accuracy over all 220: right SKU, or abstained on a NONE row;
- uom accuracy: base units per billed unit right, on positives whose SKU is right;
- coverage at 99% precision: the largest share of the 220 lines answered (most confident first) while
  the answered ones stay at least 99% correct (a NONE row answered with any SKU is wrong);
- ECE: expected calibration error of the confidence for "this answer is right", 10 equal-width bins.
"""

from __future__ import annotations

import csv
from pathlib import Path

GOLD = Path("eval/gold_line_matching.csv")


def load_gold(path: Path = GOLD) -> list[dict]:
    return list(csv.DictReader(path.open(encoding="utf-8")))


def evaluate(results: dict[str, tuple[str | None, float, int | None]], gold: list[dict], threshold: float) -> dict:
    pos = [g for g in gold if g["gold_sku_id"] != "NONE"]
    top1 = sum(results[g["id"]][0] == g["gold_sku_id"] for g in pos) / len(pos)
    right_sku = [g for g in pos if results[g["id"]][0] == g["gold_sku_id"]]
    uom = sum(results[g["id"]][2] == int(g["gold_base_qty_per_unit"]) for g in right_sku) / max(1, len(right_sku))

    def correct(g) -> bool:
        sku = results[g["id"]][0]
        return sku == g["gold_sku_id"] if g["gold_sku_id"] != "NONE" else sku is None

    ranked = sorted(gold, key=lambda g: -results[g["id"]][1])
    best_cov, hits = 0.0, 0
    for k, g in enumerate(ranked, start=1):
        hits += results[g["id"]][0] == g["gold_sku_id"]
        if hits / k >= 0.99:
            best_cov = k / len(gold)
    answered = [g for g in gold if results[g["id"]][1] >= threshold]
    abstain_acc = sum(
        (results[g["id"]][0] == g["gold_sku_id"]) if results[g["id"]][1] >= threshold else g["gold_sku_id"] == "NONE"
        for g in gold
    ) / len(gold)
    # ECE on "top answer is right" (for NONE rows the top answer is always wrong).
    bins = [[] for _ in range(10)]
    for g in gold:
        c = results[g["id"]][1]
        bins[min(9, int(c * 10))].append((c, results[g["id"]][0] == g["gold_sku_id"]))
    ece = sum(abs(sum(c for c, _ in b) / len(b) - sum(y for _, y in b) / len(b)) * len(b) for b in bins if b) / len(
        gold
    )
    return {
        "top1": round(top1, 4),
        "uom_accuracy_when_sku_right": round(uom, 4),
        "abstain_aware_accuracy": round(abstain_acc, 4),
        "answered_share_at_threshold": round(len(answered) / len(gold), 4),
        "precision_when_answered": round(
            sum(results[g["id"]][0] == g["gold_sku_id"] for g in answered) / max(1, len(answered)), 4
        ),
        "coverage_at_99_precision": round(best_cov, 4),
        "ece": round(ece, 4),
        "none_rows_abstained": sum(results[g["id"]][1] < threshold for g in gold if g["gold_sku_id"] == "NONE"),
    }
