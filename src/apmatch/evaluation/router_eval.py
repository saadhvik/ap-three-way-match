"""Choose the auto-approve threshold on calibration vendors and certify it on test vendors.

False approval: an invoice that is NOT auto-approvable (any exception) is paid without review, i.e.
it passes the Tier 0 rules, scores below the risk threshold, and is not pulled back by the
pre-payment split re-check. The false-approval rate is measured over bad invoices.

Threshold choice (calibration vendors only): candidate thresholds are tested from strictest to
loosest; each is accepted while the 95% Clopper-Pearson upper bound on its calibration
false-approval rate stays at or below 0.5%, and testing stops at the first failure (fixed-sequence
testing, so the guarantee holds despite scanning many thresholds). The last accepted threshold is
used. The test vendors are then scored once with that threshold, and the Clopper-Pearson bound on
the test false-approval rate is the reported certificate.

    uv run python -m apmatch.evaluation.router_eval
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from apmatch.evaluation.risk_eval import load, make_lgb
from apmatch.risk_features import FEATURES
from apmatch.router import AuditLog, decide, split_pullbacks, tier0_reasons

ALPHA, CONFIDENCE = 0.005, 0.95


def cp_upper(k: int, n: int, conf: float = CONFIDENCE) -> float:
    return 1.0 if k >= n else float(beta.ppf(conf, k + 1, n - k))


def outcome(d: pd.DataFrame, score: np.ndarray, thr: float, rules: np.ndarray, held: np.ndarray, recheck: bool = True):
    approved = (score < thr) & ~rules
    if recheck:
        approved &= ~held
    bad = d["y"].to_numpy() == 1
    fa = approved & bad
    return {
        "invoices": len(d),
        "bad_invoices": int(bad.sum()),
        "auto_approved": int(approved.sum()),
        "stp_rate": round(float(approved.mean()), 4),
        "false_approvals": int(fa.sum()),
        "false_approval_rate": round(float(fa.sum() / bad.sum()), 5),
        "false_approval_upper_95": round(cp_upper(int(fa.sum()), int(bad.sum())), 5),
        "false_approved_dollars": int(d["at_risk_cents"].to_numpy()[fa].sum()) / 100,
        "false_approved_exceptions": d.loc[fa, "exception"].value_counts().to_dict(),
        "good_sent_to_review_share": round(float((~approved & ~bad).sum() / (~bad).sum()), 4),
    }


def choose_threshold(d: pd.DataFrame, score: np.ndarray, rules: np.ndarray, held: np.ndarray) -> float:
    bad = d["y"].to_numpy() == 1
    cands = np.unique(np.r_[0.0, score])  # strictest (approve nothing) first
    chosen = 0.0
    for t in cands:
        approved = (score < t) & ~rules & ~held
        if cp_upper(int((approved & bad).sum()), int(bad.sum())) <= ALPHA:
            chosen = float(t)
        else:
            break
    return chosen


def run() -> dict:
    d = load()
    feats = d[FEATURES].to_numpy(float)
    tr = (d["split"] == "train").to_numpy()
    model = make_lgb().fit(feats[tr], d.loc[tr, "y"])
    d["score"] = model.predict_proba(feats)[:, 1]
    d["rules"] = [bool(tier0_reasons(r)) for r in d[FEATURES].to_dict("records")]
    held = split_pullbacks()
    d["held"] = d["doc_id"].isin(held)
    ca, te = d[d["split"] == "cal"], d[d["split"] == "test"]

    def args(x):
        return x, x["score"].to_numpy(), x["rules"].to_numpy(), x["held"].to_numpy()

    thr = choose_threshold(*args(ca))
    xc, sc, rc, hc = args(ca)
    xt, st, rt, ht = args(te)
    out = {"threshold": thr, "calibration": outcome(xc, sc, thr, rc, hc), "test": outcome(xt, st, thr, rt, ht)}

    # Ablation on test vendors (same threshold where a threshold is used).
    x, s, r, h = args(te)
    never = np.zeros(len(x), bool)
    out["ablation_test"] = {
        "rules_only": outcome(x, np.zeros(len(x)), 1.0, r, h, recheck=False),
        "model_only": outcome(x, s, thr, never, never, recheck=False),
        "rules_and_model": outcome(x, s, thr, r, h, recheck=False),
        "rules_model_and_prepayment_recheck": outcome(x, s, thr, r, h, recheck=True),
    }
    # Trade-off curve on test: straight-through rate vs false approvals across thresholds.
    curve = []
    for t in np.quantile(s, np.linspace(0.3, 0.995, 60)):
        o = outcome(x, s, float(t), r, h)
        curve.append((o["stp_rate"], o["false_approvals"], o["false_approval_upper_95"]))
    _plot(curve, out["test"])

    # Audit log for the test decisions, then verify the chain.
    log_path = Path("artifacts/audit_test.jsonl")
    log_path.unlink(missing_ok=True)
    log = AuditLog(log_path)
    for row in te.itertuples():
        dec = decide(row.doc_id, dict(zip(FEATURES, (getattr(row, f) for f in FEATURES), strict=True)), row.score, thr)
        if dec.action == "auto_approve" and row.held:
            dec.action, dec.reasons = "review", ["prepayment_split_recheck"]
        log.append({"doc_id": dec.doc_id, "action": dec.action, "risk": round(dec.risk, 6),
                    "threshold": round(thr, 6), "reasons": dec.reasons})  # fmt: skip
    out["audit_chain_verified"] = AuditLog.verify(log_path)
    return out


def _plot(curve, point, path: Path = Path("artifacts/router_tradeoff.png")) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stp, _fa, ub = zip(*curve, strict=True)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(stp, [u * 100 for u in ub], label="95% upper bound on false-approval rate")
    ax.axhline(ALPHA * 100, color="grey", ls="--", lw=0.8, label="frozen target, 0.5%")
    ax.scatter([point["stp_rate"]], [point["false_approval_upper_95"] * 100], color="black", zorder=3,
               label="threshold chosen on calibration vendors")  # fmt: skip
    ax.set(xlabel="Straight-through rate (share of all invoices auto-approved)", ylabel="False-approval rate bound (%)",
           title="Router trade-off, test vendors")  # fmt: skip
    ax.set_ylim(0, 5)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    Path("artifacts").mkdir(exist_ok=True)
    res = run()
    Path("artifacts/router_test.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
