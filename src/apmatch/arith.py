"""Arithmetic checks on an extracted invoice, and repair of OCR digit errors.

Every numeric field comes with OCR candidates: (value, probability), best first. The checks are
the invoice's own arithmetic:

    qty x unit price = line amount   (within 1 cent per line)
    sum of line amounts = subtotal
    subtotal + charges + tax = total

`reconcile` first checks the top readings. If they fail, it searches the candidates for the most
probable assignment that satisfies every check, changing at most `max_changes` fields and only to
candidates the OCR gave at least `min_prob`. Outcomes:

- consistent: the top readings already add up;
- repaired:   a few low-cost changes make everything add up (the changed fields are listed);
- flagged:    nothing plausible adds up. This is either an OCR failure or a vendor arithmetic
              error, and either way the invoice goes to a person.

Repair must not hide a vendor's arithmetic error. The benchmark in `benchmark_repair` measures
how often it does that ("false repairs").
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import product

import numpy as np

Cand = list[tuple[int, float]]  # (value, probability), best first

LINE_TOL_CENTS = 1


@dataclass
class NumLine:
    qty: Cand
    unit_price_e4: Cand
    amount_cents: Cand


@dataclass
class NumInvoice:
    lines: list[NumLine]
    subtotal_cents: Cand
    charges_cents: list[Cand]
    tax_cents: Cand
    total_cents: Cand


@dataclass
class Reconciled:
    status: str  # consistent | repaired | flagged
    values: dict = field(default_factory=dict)  # chosen values, same shape as the invoice
    changed: list[str] = field(default_factory=list)  # field paths that differ from the top reading
    violations: list[str] = field(default_factory=list)  # checks the top readings fail


def exact(v: int) -> Cand:
    return [(v, 1.0)]


def _line_ok(q: int, u: int, a: int) -> bool:
    return abs(q * u / 100 - a) <= LINE_TOL_CENTS


def violations(inv: NumInvoice) -> list[str]:
    out = []
    amounts = []
    for i, ln in enumerate(inv.lines):
        q, u, a = ln.qty[0][0], ln.unit_price_e4[0][0], ln.amount_cents[0][0]
        amounts.append(a)
        if not _line_ok(q, u, a):
            out.append(f"line{i}")
    sub = inv.subtotal_cents[0][0]
    if sum(amounts) != sub:
        out.append("subtotal")
    if sub + sum(c[0][0] for c in inv.charges_cents) + inv.tax_cents[0][0] != inv.total_cents[0][0]:
        out.append("total")
    return out


def _cost(p: float) -> float:
    return -math.log(max(p, 1e-9))


def reconcile(inv: NumInvoice, max_changes: int = 2, min_prob: float = 0.05, beam: int = 64) -> Reconciled:
    bad = violations(inv)
    top = _top_values(inv)
    if not bad:
        return Reconciled("consistent", top)

    def allowed(c: Cand) -> Cand:
        return [c[0]] + [x for x in c[1:] if x[1] >= min_prob]

    # Per line: every (qty, unit, amount) combo that multiplies out, with its cost and change count.
    line_opts = []
    for i, ln in enumerate(inv.lines):
        opts = []
        for (qi, (q, pq)), (ui, (u, pu)), (ai, (a, pa)) in product(
            enumerate(allowed(ln.qty)), enumerate(allowed(ln.unit_price_e4)), enumerate(allowed(ln.amount_cents))
        ):
            if _line_ok(q, u, a):
                ch = [f"lines[{i}].{n}" for n, k in (("qty", qi), ("unit_price_e4", ui), ("amount_cents", ai)) if k]
                opts.append((_cost(pq) + _cost(pu) + _cost(pa), ch, (q, u, a)))
        if not opts:
            return Reconciled("flagged", top, violations=bad)
        opts.sort(key=lambda o: o[0])
        line_opts.append(opts[:6])

    # Beam search over lines, keyed by running sum of amounts.
    states: list[tuple[float, int, list[str], list]] = [(0.0, 0, [], [])]
    for opts in line_opts:
        nxt = []
        for cost, s, ch, picks in states:
            for c2, ch2, val in opts:
                if len(ch) + len(ch2) <= max_changes:
                    nxt.append((cost + c2, s + val[2], ch + ch2, [*picks, val]))
        nxt.sort(key=lambda x: x[0])
        states = nxt[:beam]
        if not states:
            return Reconciled("flagged", top, violations=bad)

    best = None
    for cost, s, ch, picks in states:
        for si, (sub, ps) in enumerate(allowed(inv.subtotal_cents)):
            if sub != s:
                continue
            for combo in product(
                *[list(enumerate(allowed(c))) for c in inv.charges_cents], list(enumerate(allowed(inv.tax_cents)))
            ):
                charges, (ti, (tax, pt)) = combo[:-1], combo[-1]
                for toti, (tot, ptot) in enumerate(allowed(inv.total_cents)):
                    if sub + sum(v for _, (v, _) in charges) + tax != tot:
                        continue
                    extra = [f"charges[{k}]" for k, (ci, _) in enumerate(charges) if ci]
                    extra += [n for n, k in (("subtotal_cents", si), ("tax_cents", ti), ("total_cents", toti)) if k]
                    changes = ch + extra
                    if len(changes) > max_changes:
                        continue
                    total_cost = cost + _cost(ps) + _cost(pt) + _cost(ptot) + sum(_cost(p) for _, (_, p) in charges)
                    if best is None or total_cost < best[0]:
                        vals = {
                            "lines": [{"qty": q, "unit_price_e4": u, "amount_cents": a} for q, u, a in picks],
                            "subtotal_cents": sub,
                            "charges_cents": [v for _, (v, _) in charges],
                            "tax_cents": tax,
                            "total_cents": tot,
                        }
                        best = (total_cost, changes, vals)
    if best is None:
        return Reconciled("flagged", top, violations=bad)
    return Reconciled("repaired", best[2], changed=best[1], violations=bad)


def _top_values(inv: NumInvoice) -> dict:
    return {
        "lines": [
            {"qty": ln.qty[0][0], "unit_price_e4": ln.unit_price_e4[0][0], "amount_cents": ln.amount_cents[0][0]}
            for ln in inv.lines
        ],
        "subtotal_cents": inv.subtotal_cents[0][0],
        "charges_cents": [c[0][0] for c in inv.charges_cents],
        "tax_cents": inv.tax_cents[0][0],
        "total_cents": inv.total_cents[0][0],
    }


# ---------------------------------------------------------------------------------------------
# Simulated OCR, used to benchmark repair before a real OCR engine is wired in (week 2, part 2).

CONFUSIONS = {
    "0": "86",
    "1": "74",
    "2": "7",
    "3": "85",
    "4": "1",
    "5": "63",
    "6": "58",
    "7": "12",
    "8": "0369",
    "9": "84",
}


def ocr_candidates(value: int, rng: np.random.Generator, p_error: float, k: int = 3) -> Cand:
    """Candidates for one printed integer. With probability p_error the top reading has one digit
    confused and the true value drops to second place."""
    s = str(abs(value))
    alts: list[int] = []
    for _ in range(12):
        j = int(rng.integers(len(s)))
        if s[j] in CONFUSIONS:
            repl = CONFUSIONS[s[j]][int(rng.integers(len(CONFUSIONS[s[j]])))]
            v = int(s[:j] + repl + s[j + 1 :]) * (1 if value >= 0 else -1)
            if v != value and v not in alts:
                alts.append(v)
        if len(alts) >= k - 1:
            break
    if rng.random() < p_error and alts:
        p_top = float(rng.uniform(0.45, 0.8))
        return [(alts[0], p_top), (value, (1 - p_top) * 0.8)] + [
            (a, (1 - p_top) * 0.2 / max(1, len(alts) - 1)) for a in alts[1:]
        ]
    p_top = float(rng.uniform(0.85, 0.99))
    return [(value, p_top)] + [(a, (1 - p_top) / len(alts)) for a in alts]


def from_document(doc: dict, rng: np.random.Generator | None = None, p_error: float = 0.0) -> NumInvoice:
    """Turn a printed invoice into OCR-style candidates. p_error=0 gives exact readings."""

    def cand(v: int) -> Cand:
        return exact(v) if rng is None or p_error == 0 else ocr_candidates(v, rng, p_error)

    return NumInvoice(
        lines=[NumLine(cand(ln["qty"]), cand(ln["unit_price_e4"]), cand(ln["amount_cents"])) for ln in doc["lines"]],
        subtotal_cents=cand(doc["subtotal_cents"]),
        charges_cents=[cand(c["amount_cents"]) for c in doc["charges"]],
        tax_cents=cand(doc["tax_cents"]),
        total_cents=cand(doc["total_cents"]),
    )
