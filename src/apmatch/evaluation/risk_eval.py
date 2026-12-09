"""Train, calibrate and score the invoice risk model.

Target: the invoice is NOT auto-approvable (any exception: fraud, overbilling, duplicate, tax,
missing PO, bank change, ...). Splits are by vendor: fit on train vendors, calibrate on calibration
vendors, report on test vendors only.

Models compared:
- logistic regression on the same features (a simple baseline);
- LightGBM;
- LightGBM + an Isolation Forest anomaly score fitted on train-vendor features (unsupervised).
Each is calibrated with isotonic regression on the calibration vendors.

    uv run python -m apmatch.evaluation.risk_eval
"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from apmatch.risk_features import FEATURES

SEED = 20261208
FEAT_PATH = Path("data/features/risk_features.csv")


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(
        sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).sum() for b in range(bins) if (idx == b).any())
        / len(p)
    )


def load() -> pd.DataFrame:
    if not FEAT_PATH.exists():
        from apmatch.risk_features import write

        write(FEAT_PATH)
    f = pd.read_csv(FEAT_PATH)
    labels = pd.read_csv("data/generated/truth/labels.csv")
    meta = pd.read_csv("data/generated/meta/doc_index.csv")
    d = f.merge(labels, on="doc_id").merge(meta[["doc_id", "split"]], on="doc_id")
    d["y"] = (~d["auto_approvable"].astype(bool)).astype(int)
    return d


def report(p: np.ndarray, d: pd.DataFrame) -> dict:
    y = d["y"].to_numpy()
    flagged = p >= 0.5
    at_risk = d["at_risk_cents"].to_numpy()
    split = (d["exception"] == "split_invoice").to_numpy()
    prior = d["same_po_7d_count"].to_numpy()
    per_exc = {
        e: round(float(flagged[(d["exception"] == e).to_numpy()].mean()), 3)
        for e in sorted(d["exception"].unique())
        if e != "none"
    }
    return {
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "ece": round(ece(p, y), 4),
        "recall_at_0.5": round(float(flagged[y == 1].mean()), 4),
        "precision_at_0.5": round(float(y[flagged].mean()), 4) if flagged.any() else None,
        "dollar_recall_at_0.5": round(float(at_risk[flagged].sum() / max(1, at_risk.sum())), 4),
        "recall_by_exception_at_0.5": per_exc,
        # A split invoice's first piece arrives before any sibling exists, so nothing at arrival time
        # can show it is part of a split; later pieces can be caught.
        "split_recall_first_piece": _share(flagged, split & (prior == 0)),
        "split_recall_later_pieces": _share(flagged, split & (prior > 0)),
        "missed_dollars_by_exception": {
            e: int(v)
            for e, v in d[(d["y"] == 1).to_numpy() & ~flagged].groupby("exception")["at_risk_cents"].sum().items()
        },
    }


def _share(flagged: np.ndarray, mask: np.ndarray) -> dict:
    return {"n": int(mask.sum()), "recall": round(float(flagged[mask].mean()), 3) if mask.any() else None}


def run() -> dict:
    d = load()
    tr, ca, te = (d[d["split"] == s] for s in ("train", "cal", "test"))
    X = {k: v[FEATURES].to_numpy(float) for k, v in (("train", tr), ("cal", ca), ("test", te))}
    iso = IsolationForest(n_estimators=300, random_state=SEED).fit(X["train"])
    Xi = {k: np.c_[v, -iso.score_samples(v)] for k, v in X.items()}

    models = {
        "logistic": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)), X),
        "lightgbm": (lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31,
                                        min_child_samples=20, random_state=SEED, verbose=-1), X),
        "lightgbm_iforest": (lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31,
                                                min_child_samples=20, random_state=SEED, verbose=-1), Xi),
    }  # fmt: skip
    out = {
        "n": {"train": len(tr), "cal": len(ca), "test": len(te)},
        "test_positive_rate": round(float(te["y"].mean()), 4),
    }
    for name, (m, XX) in models.items():
        m.fit(XX["train"], tr["y"])
        raw_cal, raw_te = m.predict_proba(XX["cal"])[:, 1], m.predict_proba(XX["test"])[:, 1]
        iso_cal = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(raw_cal, ca["y"])
        p = iso_cal.predict(raw_te)
        out[name] = {"uncalibrated": report(raw_te, te), "isotonic": report(p, te)}
        if name == "lightgbm":  # chosen model: the Isolation Forest score adds nothing on test
            np.save("artifacts/risk_test_scores.npy", np.c_[raw_te, p])
            imp = sorted(zip(FEATURES, m.booster_.feature_importance("gain"), strict=True), key=lambda x: -x[1])
            out[name]["top_features_gain"] = [k for k, _ in imp[:10]]
            _reliability(p, te["y"].to_numpy(), raw_te)
    return out


def _reliability(
    p: np.ndarray, y: np.ndarray, raw: np.ndarray, path: Path = Path("artifacts/risk_reliability.png")
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    for probs, label in ((raw, "LightGBM, raw"), (p, "after isotonic")):
        bins = np.minimum((probs * 10).astype(int), 9)
        xs = [probs[bins == b].mean() for b in range(10) if (bins == b).sum() >= 5]
        ys = [y[bins == b].mean() for b in range(10) if (bins == b).sum() >= 5]
        ax.plot(xs, ys, marker="o", label=label)
    ax.plot([0, 1], [0, 1], color="grey", lw=0.8, ls="--")
    ax.set(
        xlabel="Predicted risk", ylabel="Observed share with an exception", title="Risk model reliability, test vendors"
    )
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    Path("artifacts").mkdir(exist_ok=True)
    res = run()
    Path("artifacts/risk_test.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
