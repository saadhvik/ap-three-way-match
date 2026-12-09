"""Score word-label predictions (from training/train_layoutlmv3.py) with the same decoder and metrics
as the rules baseline and the label ceiling.

    uv run python -m apmatch.evaluation.score_token_preds preds_test.jsonl [test]
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from apmatch.erp import UNSEEN_TEMPLATES
from apmatch.extraction import gold_from_document, score
from apmatch.tokens import LABELS, decode


def score_predictions(pred_path: Path, split: str = "test", layout_dir=Path("data/layout"), root=Path("data/rendered")):
    pages_in = {
        (r["doc_id"], r["page"]): r for r in map(json.loads, (layout_dir / f"{split}.jsonl").open(encoding="utf-8"))
    }
    pages: dict[str, list[tuple[int, list[dict]]]] = defaultdict(list)
    for p in map(json.loads, pred_path.open(encoding="utf-8")):
        r = pages_in[(p["doc_id"], p["page"])]
        words = [
            {"text": t, "box": [v * 1.7 if i % 2 == 0 else v * 2.2 for i, v in enumerate(b)], "label": LABELS[lab]}
            for t, b, lab in zip(r["words"], r["boxes"], p["labels"], strict=True)
        ]
        pages[p["doc_id"]].append((p["page"], words))
    preds = {k: decode([w for _, w in sorted(v, key=lambda x: x[0])]) for k, v in pages.items()}
    tpl = {r["doc_id"]: r["template_id"] for r in pages_in.values()}
    golds = {
        d["doc_id"]: gold_from_document(d)
        for d in map(json.loads, (root / split / "docs.jsonl").open(encoding="utf-8"))
    }
    res = {"all": score(preds, golds)}
    for name, keep in (("seen", lambda t: t not in UNSEEN_TEMPLATES), ("unseen", lambda t: t in UNSEEN_TEMPLATES)):
        sub = {k: g for k, g in golds.items() if keep(tpl[k])}
        if sub:
            res[name] = score(preds, sub)
    return res


if __name__ == "__main__":
    res = score_predictions(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "test")
    for part, s in res.items():
        print(
            f"{part:6} docs={s['docs']:4} header={s['header_accuracy_mean']:.3f} line_f1={s['line_f1']:.3f} "
            f"no_uom={s['line_f1_ignoring_uom']:.3f} doc_exact={s['doc_exact']:.3f}"
        )
