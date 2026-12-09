"""Extraction datasets: which invoices get rendered for training, validation and test.

- train: train-split vendors, templates 0-13, up to 100 invoices per template
- val:   calibration-split vendors, templates 0-13, up to 20 per template
- test:  test-split vendors, every template they use, up to 50 per template.
         Templates 14-19 never appear in train or val ("unseen layouts").

Selection is seeded and stratified, so the same seed always picks the same invoices.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from apmatch.render import render_to_disk

PLAN = {"train": ("train", 100), "val": ("cal", 20), "test": ("test", 50)}


def select(gen_dir: Path, seed: int = 11) -> dict[str, list[str]]:
    meta = list(csv.DictReader((gen_dir / "meta" / "doc_index.csv").open(encoding="utf-8")))
    rng = np.random.default_rng(seed)
    out: dict[str, list[str]] = {}
    for name, (split, per_tpl) in PLAN.items():
        chosen: list[str] = []
        for tid in range(20):
            ids = sorted(m["doc_id"] for m in meta if m["split"] == split and int(m["template_id"]) == tid)
            if ids:
                chosen += rng.choice(ids, size=min(per_tpl, len(ids)), replace=False).tolist()
        out[name] = sorted(chosen)
    return out


def build(gen_dir: Path = Path("data/generated"), out_dir: Path = Path("data/rendered"), seed: int = 11) -> dict:
    meta = {
        m["doc_id"]: int(m["template_id"])
        for m in csv.DictReader((gen_dir / "meta" / "doc_index.csv").open(encoding="utf-8"))
    }
    sel = select(gen_dir, seed)
    wanted = {d: name for name, ids in sel.items() for d in ids}
    docs: dict[str, list[dict]] = {k: [] for k in sel}
    with (gen_dir / "documents" / "invoices.jsonl").open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["doc_id"] in wanted:
                docs[wanted[d["doc_id"]]].append(d)
    stats = {}
    for name, ds in docs.items():
        ann = render_to_disk(ds, meta, out_dir / name, seed=seed)
        (out_dir / name / "docs.jsonl").write_text(
            "".join(json.dumps(d, sort_keys=True) + "\n" for d in ds), encoding="utf-8"
        )
        stats[name] = {"docs": len(ds), "pages": len(ann)}
    return stats
