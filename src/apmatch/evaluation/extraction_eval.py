"""Score an extractor on a rendered split, on two inputs:

- oracle: the renderer's exact words and boxes (an upper bound: perfect OCR);
- ocr:    Windows OCR run on the degraded page images (what the pipeline will really see).

Results are reported overall and separately for seen templates (0-13) and unseen ones (14-19).
OCR output is cached next to the images as ocr.jsonl so models can be compared on identical input.

    uv run python -m apmatch.evaluation.extraction_eval test
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from apmatch.baseline_rules import extract
from apmatch.erp import UNSEEN_TEMPLATES
from apmatch.extraction import gold_from_document, score
from apmatch.tokens import align, decode


def load_pages(split_dir: Path, source: str) -> tuple[dict[str, list[list[dict]]], dict[str, int]]:
    ann = sorted(
        (json.loads(x) for x in (split_dir / "annotations.jsonl").open(encoding="utf-8")),
        key=lambda a: (a["doc_id"], a["page"]),
    )
    tpl = {a["doc_id"]: a["template_id"] for a in ann}
    if source == "oracle":
        words = [[{"text": w["text"], "box": w["box"]} for w in a["words"]] for a in ann]
    else:
        cache = split_dir / "ocr.jsonl"
        if not cache.exists():
            from apmatch.ocr import read_pages

            t = time.time()
            words = read_pages([split_dir / a["image"] for a in ann])
            with cache.open("w", encoding="utf-8", newline="\n") as f:
                for a, w in zip(ann, words, strict=True):
                    f.write(json.dumps({"image": a["image"], "words": w}, separators=(",", ":")) + "\n")
            print(f"OCR: {len(ann)} pages in {time.time() - t:.0f}s", file=sys.stderr)
        by_img = {r["image"]: r["words"] for r in map(json.loads, cache.open(encoding="utf-8"))}
        words = [by_img[a["image"]] for a in ann]
    pages: dict[str, list[list[dict]]] = defaultdict(list)
    for a, w in zip(ann, words, strict=True):
        pages[a["doc_id"]].append(w)
    return pages, tpl


def evaluate(split: str = "test", root: Path = Path("data/rendered"), extractor=extract) -> dict:
    split_dir = root / split
    golds = {
        d["doc_id"]: gold_from_document(d) for d in map(json.loads, (split_dir / "docs.jsonl").open(encoding="utf-8"))
    }
    out = {}
    for source in ("oracle", "ocr", "ocr_label_ceiling"):
        pages, tpl = load_pages(split_dir, "ocr" if source == "ocr_label_ceiling" else source)
        if source == "ocr_label_ceiling":
            # Perfect field labels on the OCR words: the best any word-labelling model can do on this OCR.
            preds = _label_ceiling(split_dir, pages)
        else:
            preds = {k: extractor(v) for k, v in pages.items()}
        res = {"all": score(preds, golds)}
        for name, keep in (("seen", lambda t: t not in UNSEEN_TEMPLATES), ("unseen", lambda t: t in UNSEEN_TEMPLATES)):
            sub = {k: g for k, g in golds.items() if keep(tpl[k])}
            if sub:
                res[name] = score(preds, sub)
        out[source] = res
    return out


def _label_ceiling(split_dir: Path, pages: dict[str, list[list[dict]]]) -> dict[str, dict]:
    ann = sorted(
        (json.loads(x) for x in (split_dir / "annotations.jsonl").open(encoding="utf-8")),
        key=lambda a: (a["doc_id"], a["page"]),
    )
    rendered: dict[str, list[list[dict]]] = defaultdict(list)
    for a in ann:
        rendered[a["doc_id"]].append(a["words"])
    preds = {}
    for doc_id, pgs in pages.items():
        labelled = [
            [{**w, "label": lab} for w, lab in zip(ws, align(ws, rw), strict=True)]
            for ws, rw in zip(pgs, rendered[doc_id], strict=True)
        ]
        preds[doc_id] = decode(labelled)
    return preds


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    res = evaluate(split)
    Path("artifacts").mkdir(exist_ok=True)
    Path(f"artifacts/extraction_rules_{split}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    for source, r in res.items():
        for part, s in r.items():
            print(
                f"{source:6} {part:6} docs={s['docs']:4} header={s['header_accuracy_mean']:.3f} "
                f"line_f1={s['line_f1']:.3f} no_uom={s['line_f1_ignoring_uom']:.3f} doc_exact={s['doc_exact']:.3f}"
            )
