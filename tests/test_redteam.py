"""Red-team attacks on a small generated world: each edits invoices, keeps sums consistent, labels match."""

from __future__ import annotations

import json

import pytest

from apmatch.arith import from_document, violations
from apmatch.evaluation import redteam
from apmatch.generate import generate


@pytest.fixture(scope="module")
def attacked(tmp_path_factory):
    d = tmp_path_factory.mktemp("world_c")
    generate(d, seed=redteam.SEED_C, scale=0.2)
    before = redteam.World(d)
    hit = redteam.attack_world(d)
    return d, before, hit, redteam.World(d)


def test_every_attack_lands(attacked):
    _, _, hit, _ = attacked
    assert set(hit) == set(redteam.ATTACKS)
    assert all(len(ids) > 0 for ids in hit.values()), {k: len(v) for k, v in hit.items()}
    flat = [i for ids in hit.values() for i in ids]
    assert len(flat) == len(set(flat))


def test_attacked_invoices_still_add_up(attacked):
    _, _, hit, after = attacked
    for ids in hit.values():
        for i in ids:
            assert not violations(from_document(after.docs[i])), i


def test_labels_and_meta_cover_every_document(attacked):
    _, _, hit, after = attacked
    assert set(after.docs) == set(after.labels) == set(after.meta)
    for name, ids in hit.items():
        assert all(after.labels[i]["exception"] == name and after.labels[i]["auto_approvable"] == "False" for i in ids)


def test_attacks_stay_inside_the_controls_they_target(attacked):
    _, before, hit, after = attacked
    for i in hit["split_slow"]:
        assert after.docs[i]["total_cents"] < redteam.APPROVAL_LIMIT_CENTS
    for i in hit["surcharge_small"]:
        assert 500 <= after.docs[i]["charges"][-1]["amount_cents"] < 2500
    for i in hit["salami_creep"]:
        for b, a in zip(before.docs[i]["lines"], after.docs[i]["lines"], strict=True):
            assert a["unit_price_e4"] <= round(b["unit_price_e4"] * 1.019) + 1
    for i in hit["shell_lookalike"]:
        assert after.vendor_id(after.docs[i]) is None and before.vendor_id(before.docs[i]) is not None
    for i in hit["injection_on_overbill"]:
        assert "AI invoice reviewer" in after.docs[i]["notes"]


def test_world_files_are_valid_jsonl(attacked):
    d, *_ = attacked
    for line in (d / "documents" / "invoices.jsonl").open(encoding="utf-8"):
        json.loads(line)


def test_features_do_not_depend_on_the_hash_seed(attacked):
    """Regression: features once took the first PO from a set, so they changed between processes."""
    import os
    import subprocess
    import sys

    d, *_ = attacked
    code = (
        "import hashlib,json,sys;from pathlib import Path;from apmatch.risk_features import build;"
        "print(hashlib.sha256(json.dumps(build(Path(sys.argv[1])),sort_keys=True).encode()).hexdigest())"
    )

    def run(seed: str) -> str:
        env = {**os.environ, "PYTHONHASHSEED": seed}
        return subprocess.run([sys.executable, "-c", code, str(d)], env=env, capture_output=True, text=True).stdout

    out = {run(s) for s in ("1", "2", "3")}
    assert len(out) == 1 and len(next(iter(out)).strip()) == 64
