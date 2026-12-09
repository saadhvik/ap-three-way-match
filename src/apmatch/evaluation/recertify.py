"""Re-certify the router on a fresh synthetic world after the first certificate missed.

Why: the first threshold (week 4, router_eval) sat at the loosest score with zero false approvals
on only 917 calibration bad invoices. That edge is optimistic, and the test vendors crossed it
(5 false approvals of 1,083, 95% bound 0.97% against the frozen 0.5%). Those test vendors have now
been seen, so a changed method must be certified on data nobody has looked at.

The changed method, fixed before world B was generated or scored:
1. More bad invoices for the threshold choice. World-A train vendors are scored out of fold
   (5 folds grouped by vendor) and pooled with the calibration vendors: about 3,800 bad invoices
   instead of 917.
2. A design rate below the target. The certificate is a 95% Clopper-Pearson bound on the
   certification set, so the true rate has to sit well under 0.5% for the bound to clear it.
   The threshold is chosen by fixed-sequence testing at a design bound of 0.25% on the pool.

The frozen system (LightGBM fitted on world-A train vendors, the Tier 0 rules, the pre-payment
re-check, the threshold) is then applied once to world B: a new generator seed, so every vendor,
PO, receipt and invoice is new. All of world B is the certification set.

    uv run python -m apmatch.evaluation.recertify
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from apmatch.evaluation.risk_eval import make_lgb
from apmatch.evaluation.router_eval import cp_upper, outcome
from apmatch.risk_features import FEATURES, build
from apmatch.router import split_pullbacks, tier0_reasons

WORLD_A = Path("data/generated")
WORLD_B = Path("data/generated_b")
SEED_B = 20270101
DESIGN_BOUND = 0.0025


def world(gen_dir: Path) -> pd.DataFrame:
    f = pd.DataFrame.from_dict(build(gen_dir), orient="index").rename_axis("doc_id").reset_index()
    labels = pd.read_csv(gen_dir / "truth" / "labels.csv")
    meta = pd.read_csv(gen_dir / "meta" / "doc_index.csv")
    d = f.merge(labels, on="doc_id").merge(meta[["doc_id", "split"]], on="doc_id")
    d["y"] = (~d["auto_approvable"].astype(bool)).astype(int)
    d["rules"] = [bool(tier0_reasons(r)) for r in d[FEATURES].to_dict("records")]
    d["held"] = d["doc_id"].isin(split_pullbacks(gen_dir))
    return d


def choose(score: np.ndarray, bad: np.ndarray, rules: np.ndarray, held: np.ndarray, bound: float) -> float:
    chosen = 0.0
    for t in np.unique(np.r_[0.0, score]):
        k = int(((score < t) & ~rules & ~held & bad).sum())
        if cp_upper(k, int(bad.sum())) <= bound:
            chosen = float(t)
        else:
            break
    return chosen


def run() -> dict:
    a = world(WORLD_A)
    X = a[FEATURES].to_numpy(float)
    tr = (a["split"] == "train").to_numpy()
    model = make_lgb().fit(X[tr], a.loc[tr, "y"])

    oof = np.zeros(int(tr.sum()))
    for fit_idx, pred_idx in GroupKFold(n_splits=5).split(X[tr], groups=a.loc[tr, "vendor_id"]):
        m = make_lgb().fit(X[tr][fit_idx], a.loc[tr, "y"].to_numpy()[fit_idx])
        oof[pred_idx] = m.predict_proba(X[tr][pred_idx])[:, 1]
    a["score"] = model.predict_proba(X)[:, 1]
    a.loc[tr, "score"] = oof
    pool = a[a["split"].isin(["train", "cal"])]
    thr = choose(pool["score"].to_numpy(), pool["y"].to_numpy() == 1, pool["rules"].to_numpy(),
                 pool["held"].to_numpy(), DESIGN_BOUND)  # fmt: skip

    if not (WORLD_B / "truth" / "labels.csv").exists():
        from apmatch.generate import generate

        generate(WORLD_B, seed=SEED_B)
    b = world(WORLD_B)
    b["score"] = model.predict_proba(b[FEATURES].to_numpy(float))[:, 1]

    def o(x: pd.DataFrame) -> dict:
        return outcome(x, x["score"].to_numpy(), thr, x["rules"].to_numpy(), x["held"].to_numpy())

    ca, te = a[a["split"] == "cal"], a[a["split"] == "test"]
    return {
        "design_bound": DESIGN_BOUND,
        "threshold": thr,
        "pool_world_a_train_oof_plus_cal": o(pool),
        "world_b_certification": o(b),
        "world_b_by_exception_caught": {
            e: round(float(1 - (((b["score"] < thr) & ~b["rules"] & ~b["held"])[b["exception"] == e]).mean()), 4)
            for e in sorted(b["exception"].unique())
            if e != "none"
        },
        "for_reference_world_a_cal": o(ca),
        "for_reference_world_a_test_already_seen": o(te),
    }


if __name__ == "__main__":
    Path("artifacts").mkdir(exist_ok=True)
    res = run()
    Path("artifacts/router_recertify.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
