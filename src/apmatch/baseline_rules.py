"""Rules baseline extractor: words and boxes in, extraction schema out.

It sees only word text and positions (field labels are stripped). It uses generic invoice
conventions (keywords such as "invoice", "due", "subtotal", "routing"; money is the rightmost
number on a row), not the renderer's template list. That keeps it an honest baseline: anything
it gets right on unseen templates comes from general rules, not from knowing the layouts.
"""

from __future__ import annotations

import re
from datetime import datetime

NUM = re.compile(r"^-?\$?\d{1,3}(?:,\d{3})*(?:\.\d+)?$|^-?\$?\d+(?:\.\d+)?$")
DATE_PATTERNS = ["%Y-%m-%d", "%m/%d/%Y", "%m-%d-%y", "%d %b %Y", "%B %d, %Y", "%b %d, %Y", "%m/%d/%y"]
DATE_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|\d{1,2}-\d{1,2}-\d{2}|"
    r"\d{1,2} [A-Z][a-z]{2} \d{4}|[A-Z][a-z]+ \d{1,2}, \d{4}"
)
PO_RE = re.compile(r"\bP[O0][\s-]?\d{5,7}\b|\bPO\d{5,7}\b", re.I)
UOM_RE = re.compile(r"^[A-Z][A-Z0-9]{0,6}$")


def _num(tok: str) -> float | None:
    t = tok.replace("USD", "").strip()
    if not NUM.match(t):
        return None
    return float(t.replace("$", "").replace(",", ""))


def _cents(tok: str) -> int | None:
    v = _num(tok)
    return None if v is None else round(v * 100)


def _date(s: str) -> str | None:
    for m in DATE_RE.finditer(s):
        for fmt in DATE_PATTERNS:
            try:
                return datetime.strptime(m.group(0), fmt).date().isoformat()
            except ValueError:
                continue
    return None


def rows(words: list[dict]) -> list[list[dict]]:
    """Group words into visual rows by vertical centre, tolerant of slight rotation."""
    ws = sorted(words, key=lambda w: ((w["box"][1] + w["box"][3]) / 2, w["box"][0]))
    out: list[list[dict]] = []
    for w in ws:
        cy = (w["box"][1] + w["box"][3]) / 2
        h = w["box"][3] - w["box"][1]
        if out:
            last = out[-1]
            lcy = sum((x["box"][1] + x["box"][3]) / 2 for x in last) / len(last)
            if abs(cy - lcy) < 0.5 * max(h, 10):
                last.append(w)
                continue
        out.append([w])
    return [sorted(r, key=lambda w: w["box"][0]) for r in out]


def _text(row: list[dict]) -> str:
    return " ".join(w["text"] for w in row)


def extract(pages: list[list[dict]]) -> dict:
    out: dict = {
        "vendor_name": None,
        "invoice_number": None,
        "invoice_date": None,
        "due_date": None,
        "po_refs": [],
        "subtotal_cents": None,
        "tax_cents": None,
        "total_cents": None,
        "charges_cents": [],
        "remit_routing": None,
        "remit_account": None,
        "lines": [],
    }
    all_rows = [r for pg in pages for r in rows(pg)]
    first = rows(pages[0]) if pages else []

    # Vendor name: the row of tallest text in the top fifth of page 1, ignoring the word INVOICE
    # and short monogram logos (one word of three letters or fewer).
    cands = []
    for r in first:
        ws = [w for w in r if w["box"][1] < 2200 * 0.2 and w["text"].upper() != "INVOICE"]
        if not ws or (len(ws) == 1 and len(ws[0]["text"]) <= 3):
            continue
        h = max(w["box"][3] - w["box"][1] for w in ws)
        cands.append((h, -ws[0]["box"][1], ws))
    if cands:
        h, _, ws = max(cands, key=lambda c: (c[0], c[1]))
        out["vendor_name"] = " ".join(w["text"] for w in ws if w["box"][3] - w["box"][1] >= h * 0.6) or None

    in_table = False
    columns: list = []
    totals_seen = False
    for r in all_rows:
        t = _text(r)
        low = t.lower()
        nums = [(w, _num(w["text"])) for w in r if _num(w["text"]) is not None]

        if out["invoice_number"] is None and re.search(r"\b(invoice|inv)\b", low) and "date" not in low:
            m = re.search(r"\b(?:invoice|inv)\b\.?\s*(?:#|no\.?|number)\s*:?\s*([A-Za-z0-9][A-Za-z0-9\-/]*)", t, re.I)
            if m:
                out["invoice_number"] = m.group(1)
        if "due" in low and out["due_date"] is None:
            out["due_date"] = _date(t)
        elif "date" in low and out["invoice_date"] is None:
            out["invoice_date"] = _date(t)
        if not totals_seen and not in_table:
            out["po_refs"] += [m.group(0) for m in PO_RE.finditer(t) if m.group(0) not in out["po_refs"]]
        if "routing" in low or "aba" in low.split():
            m = re.search(r"\b\d{9}\b", t)
            out["remit_routing"] = m.group(0) if m else out["remit_routing"]
        if re.search(r"\b(account|acct)\b", low) and "payable" not in low:
            m = re.search(r"\b\d{6,17}\b", t)
            out["remit_account"] = m.group(0) if m else out["remit_account"]

        # Totals block.
        if nums and re.search(r"sub\s*-?total", low):
            out["subtotal_cents"] = (
                _cents(r[-1]["text"]) if _cents(r[-1]["text"]) is not None else _cents(nums[-1][0]["text"])
            )
            totals_seen, in_table = True, False
            continue
        if totals_seen and nums and "tax" in low:
            out["tax_cents"] = round(nums[-1][1] * 100)
            continue
        if totals_seen and nums and re.search(r"\btotal\b", low):
            out["total_cents"] = round(nums[-1][1] * 100)
            continue
        if totals_seen and nums and out["total_cents"] is None and re.search(r"[a-z]", low):
            out["charges_cents"].append(round(nums[-1][1] * 100))
            continue

        # Table header: a row naming a quantity column and a price/amount column, without numbers.
        flat = low.replace(" ", "")  # OCR may split a header word: "Qu antity"
        if not nums and re.search(r"qty|quantity|units|shipped", flat) and re.search(r"price|rate|amount|total", flat):
            in_table = True
            columns = _columns(r)
            continue
        if in_table and len(nums) >= 3:
            line = _row_by_columns(r, columns) or _table_row(r)
            if line:
                out["lines"].append(line)
    return out


def _columns(header: list[dict]) -> list[tuple[str, float, float]]:
    """Group header words into labels (small horizontal gaps) and classify each label."""
    labels: list[list[dict]] = []
    for w in header:
        if labels and w["box"][0] - labels[-1][-1]["box"][2] < 22:
            labels[-1].append(w)
        else:
            labels.append([w])
    cols = []
    for lab in labels:
        t = "".join(w["text"] for w in lab).lower()
        if re.search(r"price|rate|each", t):
            kind = "price"
        elif re.search(r"amount|total|ext", t):
            kind = "amount"
        elif re.search(r"qty|quantity|units|shipped", t):
            kind = "qty"
        elif re.search(r"uom|u/m|unit|pack", t):
            kind = "uom"
        elif re.search(r"desc|product|detail", t):
            kind = "description"
        else:
            kind = "other"
        cols.append((kind, lab[0]["box"][0], lab[-1]["box"][2]))
    return cols


def _row_by_columns(r: list[dict], cols: list[tuple[str, float, float]]) -> dict | None:
    """Assign each token to the header label it lines up with (left edge for text, right edge for numbers)."""
    if not cols or not {"qty", "price", "amount"} <= {c[0] for c in cols}:
        return None
    cells: dict[str, list[str]] = {}
    for i, w in enumerate(r):
        is_num = _num(w["text"]) is not None
        # Text columns are left-aligned: a token belongs to the label whose left edge is the nearest one at or
        # before it. Numbers are right-aligned: match on the right edge.
        near = min(cols, key=lambda c: abs(c[2] - w["box"][2]))
        if is_num and abs(near[2] - w["box"][2]) < 40:
            kind = near[0]
        else:
            before = [c for c in cols if c[1] <= w["box"][0] + 15]
            kind = (max(before, key=lambda c: c[1]) if before else cols[0])[0]
        if kind in ("price", "amount", "qty") and not is_num:
            kind = "uom" if i and UOM_RE.match(w["text"]) and "uom" not in {c[0] for c in cols} else "description"
        cells.setdefault(kind, []).append(w["text"])
    try:
        q = _num(cells["qty"][-1])
        price = _num(cells["price"][-1])
        amount = _cents(cells["amount"][-1])
    except (KeyError, IndexError):
        return None
    if q is None or price is None or amount is None or q != int(q):
        return None
    uom = (cells.get("uom") or [None])[0]
    return {
        "description": " ".join(cells.get("description", [])),
        "qty": int(q),
        "uom": uom,
        "unit_price_e4": round(price * 10_000),
        "amount_cents": amount,
    }


def _table_row(r: list[dict]) -> dict | None:
    toks = r
    idx = [i for i, w in enumerate(toks) if _num(w["text"]) is not None]
    if len(idx) < 3:
        return None
    amount = _cents(toks[idx[-1]]["text"])
    price = _num(toks[idx[-2]]["text"])
    q = _num(toks[idx[-3]]["text"])
    if amount is None or price is None or q is None or q != int(q):
        return None
    qty_i, price_i = idx[-3], idx[-2]
    between = [w["text"] for w in toks[qty_i + 1 : price_i]]
    uom = between[0] if between and UOM_RE.match(between[0]) else None
    if uom is None and price_i + 1 < len(toks) and UOM_RE.match(toks[price_i + 1]["text"]):
        uom = toks[price_i + 1]["text"]
    if uom is None:  # UoM printed before the quantity
        prev = toks[qty_i - 1]["text"] if qty_i > 0 else ""
        uom = prev if UOM_RE.match(prev) else None
    desc = " ".join(w["text"] for w in toks[:qty_i] if w["text"] != uom)
    return {
        "description": desc,
        "qty": int(q),
        "uom": uom,
        "unit_price_e4": round(price * 10_000),
        "amount_cents": amount,
    }
