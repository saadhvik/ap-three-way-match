"""Word-level field labels on OCR output, for training and decoding a layout model.

align(): give each OCR word the label of the rendered word it overlaps most. The renderer knows
         exactly which printed word is which field, so this turns OCR output into training data.
decode(): turn labelled words (from a model, or from align() as an upper bound) into the
          extraction schema. It only uses labels and positions, so the same decoder scores the
          model and the ceiling.
"""

from __future__ import annotations

import re

from apmatch.baseline_rules import PO_RE, _date, _num, rows

LABELS = [
    "O",
    "vendor_name",
    "vendor_address",
    "invoice_number",
    "invoice_date",
    "due_date",
    "terms",
    "po_ref",
    "bill_to",
    "line_part",
    "line_description",
    "line_qty",
    "line_uom",
    "line_unit_price",
    "line_amount",
    "subtotal",
    "charge_label",
    "charge_amount",
    "tax",
    "total",
    "remit_bank",
    "remit_routing",
    "remit_account",
    "notes",
    "hidden_text",
]
LABEL2ID = {x: i for i, x in enumerate(LABELS)}


def _inter(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h)


def align(ocr_words: list[dict], rendered_words: list[dict], min_cover: float = 0.3) -> list[str]:
    """Label each OCR word by the rendered word covering the largest share of its box."""
    out = []
    for w in ocr_words:
        area = max(1e-6, (w["box"][2] - w["box"][0]) * (w["box"][3] - w["box"][1]))
        best, cover = "O", 0.0
        for r in rendered_words:
            c = _inter(w["box"], r["box"]) / area
            if c > cover:
                best, cover = r["label"], c
        out.append(best if cover >= min_cover else "O")
    return out


def decode(pages: list[list[dict]]) -> dict:
    """pages: one list per page of {"text", "box", "label"}. Returns the extraction schema."""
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
    first: dict[str, list[str]] = {}
    for pg in pages:
        for row in rows([w for w in pg if w["label"] != "O"]):
            by: dict[str, list[str]] = {}
            for w in row:
                by.setdefault(w["label"], []).append(w["text"])
            for lab, ws in by.items():
                first.setdefault(lab, ws)
            if "charge_amount" in by:
                c = _money(by["charge_amount"])
                if c is not None:
                    out["charges_cents"].append(c)
            if "line_amount" in by:
                line = _line(by)
                if line:
                    out["lines"].append(line)
            if "po_ref" in by:
                for m in PO_RE.finditer(" ".join(by["po_ref"])):
                    if m.group(0) not in out["po_refs"]:
                        out["po_refs"].append(m.group(0))

    def text(lab, sep=" "):
        return sep.join(first[lab]) if lab in first else None

    out["vendor_name"] = text("vendor_name")
    out["invoice_number"] = text("invoice_number", "")
    out["invoice_date"] = _date(text("invoice_date") or "")
    out["due_date"] = _date(text("due_date") or "")
    for lab, key in (("subtotal", "subtotal_cents"), ("tax", "tax_cents"), ("total", "total_cents")):
        if lab in first:
            out[key] = _money(first[lab])
    for lab in ("remit_routing", "remit_account"):
        if lab in first:
            out[lab] = re.sub(r"\D", "", "".join(first[lab])) or None
    return out


def _joined(words: list[str]) -> float | None:
    """Parse a number OCR may have split ("88" ".80") or suffixed ("1,537.04" "USD")."""
    t = "".join(words).upper().replace("USD", "").replace("$", "").replace(" ", "")
    return _num(t)


def _money(words: list[str]) -> int | None:
    v = _joined(words)
    return None if v is None else round(v * 100)


def _line(by: dict[str, list[str]]) -> dict | None:
    q = _joined(by.get("line_qty", []))
    p = _joined(by.get("line_unit_price", []))
    a = _money(by["line_amount"])
    if q is None or p is None or a is None or q != int(q):
        return None
    return {
        "description": " ".join(by.get("line_description", [])),
        "qty": int(q),
        "uom": (by.get("line_uom") or [None])[0],
        "unit_price_e4": round(p * 10_000),
        "amount_cents": a,
    }


def export(split_dir, out_path) -> dict:
    """Write one JSON line per page: OCR words, boxes scaled to 0-1000 (LayoutLM convention), label ids
    aligned from the renderer, and the image file name. Returns label counts."""
    import json
    from collections import Counter
    from pathlib import Path

    split_dir, out_path = Path(split_dir), Path(out_path)
    ocr = {r["image"]: r["words"] for r in map(json.loads, (split_dir / "ocr.jsonl").open(encoding="utf-8"))}
    counts: Counter = Counter()
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for a in map(json.loads, (split_dir / "annotations.jsonl").open(encoding="utf-8")):
            ws = [w for w in ocr[a["image"]] if w["text"].strip()]
            labs = align(ws, a["words"])
            counts.update(labs)
            boxes = [
                [
                    max(0, min(1000, round(1000 * v / (a["width"] if i % 2 == 0 else a["height"]))))
                    for i, v in enumerate(w["box"])
                ]
                for w in ws
            ]
            rec = {
                "doc_id": a["doc_id"],
                "page": a["page"],
                "image": a["image"],
                "template_id": a["template_id"],
                "words": [w["text"] for w in ws],
                "boxes": boxes,
                "labels": [LABEL2ID[x] for x in labs],
            }
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
    return dict(counts)
