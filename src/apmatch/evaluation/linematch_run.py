"""Compare line matchers on the hand-written gold set. Everything is fitted and calibrated on
generated lines from train- and calibration-split vendors; the gold set is only scored.

    uv run python -m apmatch.evaluation.linematch_run
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

from apmatch.evaluation.linematch_eval import evaluate, load_gold
from apmatch.linematch import BM25, Catalogue, Embedder, Matcher, build_pairs, resolve_uom

FT_MODEL = Path("artifacts/models/bge-small-apmatch")


def _threshold(m: Matcher, cal: list[dict], target: float = 0.97, holdout_share: float = 0.2) -> float:
    """Lowest confidence threshold at which answered calibration lines are >= target precise
    (with a share of lines whose SKU is hidden, so that answering them is an error). The target is
    97%, not 99%: generated calibration lines are often truncated ("... BLUE SI"), and when their SKU
    is hidden a near-identical sibling remains, so 99% is not reachable on this calibration set."""
    rng = random.Random(7)
    scored = []
    for p in cal:
        hide = rng.random() < holdout_share
        sku, prob, conf = m.score(p["text"], exclude=p["sku"] if hide else None)
        z = m.platt[0] * math.log(prob / max(1e-6, 1 - prob)) + m.platt[1] * conf + m.platt[2]
        scored.append((1 / (1 + math.exp(-z)), (not hide) and sku == p["sku"]))
    scored.sort(key=lambda x: -x[0])
    best, hits = 1.0, 0
    for k, (c, ok) in enumerate(scored, start=1):
        hits += ok
        if hits / k >= target:
            best = c
    return best


def run() -> dict:
    cat = Catalogue.load()
    gold = load_gold()
    tr = build_pairs(split="train")
    random.Random(0).shuffle(tr)
    cal = build_pairs(split="cal")
    random.Random(1).shuffle(cal)
    fit_set, cal_fit, cal_thr = tr[:1500], cal[:1000], cal[1000:]
    out = {}

    bm = BM25(cat.text)
    res = {}
    for g in gold:
        s = bm.scores(g["vendor_text"])
        top = max(s, key=s.get)
        res[g["id"]] = (top, 1.0, resolve_uom(g["billed_uom"], g["vendor_text"], cat.uoms.get(top, {})))
    out["bm25"] = evaluate(res, gold, threshold=0.0)

    variants = {"rerank_lexical": None, "rerank_hybrid_bge": "BAAI/bge-small-en-v1.5"}
    if FT_MODEL.exists():
        variants["rerank_hybrid_bge_finetuned"] = str(FT_MODEL)
    for name, model in variants.items():
        emb = Embedder(cat, model) if model else None
        m = Matcher(cat, emb).fit(fit_set).calibrate(cal_fit)
        thr = _threshold(m, cal_thr)
        res = {g["id"]: m.predict(g["vendor_text"], g["billed_uom"]) for g in gold}
        out[name] = {"threshold": round(thr, 4), **evaluate(res, gold, threshold=thr)}
    return out


if __name__ == "__main__":
    res = run()
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/linematch_gold.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    for k, v in res.items():
        print(k, json.dumps(v))
