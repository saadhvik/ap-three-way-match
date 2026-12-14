"""Test the cumulative pre-payment re-check against split purchases, on worlds nobody has scored.

The red team (world C) beat the 7-day re-check by spreading a split purchase over 16 days. Looking at
worlds A and C led to a new rule, `router.cumulative_pullbacks`. Both are therefore used up for
judging it. This file was committed before worlds D, E and F (three new seeds) existed. The model and
the threshold are the frozen ones from `recertify.py`; a rule that only adds holds cannot raise the
false-approval count, so the threshold is not chosen again.

Each world is scored clean, then once per attack on its own copy. Every attack takes all clean
invoices between 1.02 and 2.9 times the $5,000 limit that can be divided as described:

- split_8d, split_20d, split_45d, split_70d: 3 invoices on the same PO references, that many days
  apart. 45 and 70 days outlast some or all payment terms (30 to 60 days), so an early piece can be
  paid before a later one exists.
- split_by_po: aimed at the new rule. A consolidated invoice is re-issued as one invoice per PO,
  8 days apart, each citing only its own PO, so no two pieces share a reference.

Targets, fixed here:
1. split_8d to split_70d: no purchase has auto-approved pieces that together reach the limit.
2. Clean worlds pooled: the new rule lowers straight-through by at most 1 point.
3. Clean worlds pooled: 95% bound on false approvals <= 0.5% and straight-through >= 60%.
split_by_po has no target; it is expected to get through, and it is reported.

Also reported: straight-through if every invoice at or over the limit goes to the second approver
the ERP policy asks for. The router has never enforced that.

    uv run python -m apmatch.evaluation.split_fix
"""

from __future__ import annotations

import copy
import json
import shutil
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from apmatch.evaluation.recertify import WORLD_A, world
from apmatch.evaluation.redteam import World, _clean
from apmatch.evaluation.risk_eval import make_lgb
from apmatch.evaluation.router_eval import cp_upper
from apmatch.risk_features import APPROVAL_LIMIT_CENTS, FEATURES, _po_number
from apmatch.router import cumulative_pullbacks

SEEDS = {"d": 20270401, "e": 20270402, "f": 20270403}
GAPS = {"split_8d": 8, "split_20d": 20, "split_45d": 45, "split_70d": 70}
ATTACKS = [*GAPS, "split_by_po"]


def _thirds(d: dict) -> list[list[dict]] | None:
    ls = d["lines"]
    if len(ls) < 3:
        return None
    i, j = len(ls) // 3, 2 * len(ls) // 3
    return [ls[:i], ls[i:j], ls[j:]]


def _by_po(d: dict) -> list[list[dict]] | None:
    groups: dict[str, list[dict]] = {}
    for ln in d["lines"]:
        po = _po_number(ln["po_ref"]) if ln["po_ref"] else None
        if not po:
            return None
        groups.setdefault(po, []).append(ln)
    return list(groups.values()) if len(groups) >= 2 else None


def split_attack(w: World, name: str) -> list[list[str]]:
    """Apply one attack to every eligible invoice; returns the doc ids of each split purchase."""
    gap, by_po = GAPS.get(name, 8), name == "split_by_po"
    purchases = []
    for i in _clean(w, set()):
        d = w.docs[i]
        if not 1.02 * APPROVAL_LIMIT_CENTS <= d["total_cents"] < 2.9 * APPROVAL_LIMIT_CENTS:
            continue
        parts = _by_po(d) if by_po else _thirds(d)
        if parts is None:
            continue
        pieces = []
        for j, part in enumerate(parts):
            p = copy.deepcopy(d)
            p["lines"], p["charges"] = copy.deepcopy(part), (d["charges"] if j == 0 else [])
            if by_po:
                p["po_refs"] = [part[0]["po_ref"]]
            if j:
                p["invoice_number"] = f"{d['invoice_number']}{j + 1}"
                for k in ("invoice_date", "due_date"):
                    p[k] = (date.fromisoformat(d[k]) + timedelta(days=gap * j)).isoformat()
            w.retax(p)
            pieces.append(p)
        if any(p["total_cents"] >= APPROVAL_LIMIT_CENTS for p in pieces):
            continue
        w.docs[i] = pieces[0]
        w.mark(i, name, pieces[0]["total_cents"])
        ids, arr = [i], datetime.fromisoformat(w.meta[i]["arrival_ts"])
        for j, p in enumerate(pieces[1:], start=1):
            new = w.add(p, i, arr + timedelta(days=gap * j))
            w.mark(new, name, p["total_cents"], related=i)
            ids.append(new)
        purchases.append(ids)
    w.save()
    return purchases


def _score(gen_dir: Path, model, thr: float) -> pd.DataFrame:
    d = world(gen_dir)
    base = (model.predict_proba(d[FEATURES].to_numpy(float))[:, 1] < thr) & ~d["rules"]
    d["ok_old"] = base & ~d["held"]
    d["ok_new"] = base & ~d["doc_id"].isin(cumulative_pullbacks(gen_dir))
    return d


def _attack_row(d: pd.DataFrame, purchases: list[list[str]], col: str) -> dict:
    ok, total = dict(zip(d["doc_id"], d[col], strict=True)), dict(zip(d["doc_id"], d["total_cents"], strict=True))
    paid = [sum(int(total[i]) for i in ids if ok[i]) for ids in purchases]
    return {
        "invoices_through": sum(bool(ok[i]) for ids in purchases for i in ids),
        "dollars_through": sum(paid) / 100,
        "purchases_fully_paid": sum(all(ok[i] for i in ids) for ids in purchases),
        "purchases_paid_to_limit": sum(x >= APPROVAL_LIMIT_CENTS for x in paid),
    }


def _clean_row(d: pd.DataFrame, ok: pd.Series) -> dict:
    bad = d["y"] == 1
    k, n = int((ok & bad).sum()), int(bad.sum())
    return {
        "invoices": len(d),
        "bad_invoices": n,
        "false_approvals": k,
        "false_approval_upper_95": round(cp_upper(k, n), 5),
        "stp_rate": round(float(ok.mean()), 4),
        "good_sent_to_review_share": round(float((~ok & ~bad).sum() / (~bad).sum()), 4),
    }


def run() -> dict:
    from apmatch.generate import generate

    thr = json.loads(Path("artifacts/router_recertify.json").read_text(encoding="utf-8"))["threshold"]
    a = world(WORLD_A)
    tr = (a["split"] == "train").to_numpy()
    model = make_lgb().fit(a.loc[tr, FEATURES].to_numpy(float), a.loc[tr, "y"])

    clean, rows = [], {n: {"ok_old": [], "ok_new": [], "purchases": 0, "invoices": 0} for n in ATTACKS}
    for key, seed in SEEDS.items():
        src = Path(f"data/generated_{key}")
        if not (src / "truth" / "labels.csv").exists():
            generate(src, seed=seed)
        clean.append(_score(src, model, thr))
        for name in ATTACKS:
            dst = Path(f"data/generated_{key}_{name}")
            shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(src, dst)
            purchases = split_attack(World(dst), name)
            d = _score(dst, model, thr)
            rows[name]["purchases"] += len(purchases)
            rows[name]["invoices"] += sum(map(len, purchases))
            for col in ("ok_old", "ok_new"):
                rows[name][col].append(_attack_row(d, purchases, col))
            shutil.rmtree(dst)

    def pool(parts: list[dict]) -> dict:
        return {k: round(sum(p[k] for p in parts), 2) for k in parts[0]}

    c = pd.concat(clean, ignore_index=True)
    over = c["total_cents"].astype(int) >= APPROVAL_LIMIT_CENTS
    return {
        "threshold": thr,
        "attacks": {
            n: {"purchases": r["purchases"], "invoices": r["invoices"],
                "seven_day": pool(r["ok_old"]), "cumulative": pool(r["ok_new"])}
            for n, r in rows.items()
        },
        "clean_pooled": {
            "seven_day": _clean_row(c, c["ok_old"]),
            "cumulative": _clean_row(c, c["ok_new"]),
            "cumulative_plus_second_approver": _clean_row(c, c["ok_new"] & ~over),
            "auto_approved_at_or_over_limit": int((c["ok_new"] & over).sum()),
        },
        "clean_by_world": {k: _clean_row(d, d["ok_new"]) for k, d in zip(SEEDS, clean, strict=True)},
    }  # fmt: skip


if __name__ == "__main__":
    res = run()
    Path("artifacts/split_fix.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
