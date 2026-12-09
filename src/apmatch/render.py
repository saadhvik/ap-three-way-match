"""Render invoice documents to page images with word-level labelled boxes.

Each of the 20 templates fixes fonts, header arrangement, column order and labels, date and money
formats and table style. Scan noise (rotation, blur, speckle, JPEG) is applied per page, and every
word box is transformed with the page, so the labels stay exact.

Fonts are the DejaVu set shipped with matplotlib, so rendering is the same on any OS.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from datetime import date
from functools import cache
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1700, 2200  # US Letter at 200 dpi
MARGIN = 110
FONT_DIR = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
FONTS = {
    "sans": ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf"),
    "serif": ("DejaVuSerif.ttf", "DejaVuSerif-Bold.ttf"),
    "mono": ("DejaVuSansMono.ttf", "DejaVuSansMono-Bold.ttf"),
}
DATE_FORMATS = ["%Y-%m-%d", "%m/%d/%Y", "%d %b %Y", "%B %d, %Y", "%b %d, %Y", "%m-%d-%y"]
COLS = {
    "part": ["Item #", "Part No.", "SKU", "Item Code", "Our Part"],
    "description": ["Description", "Item Description", "Product", "Details"],
    "qty": ["Qty", "Quantity", "QTY SHIPPED", "Units"],
    "uom": ["UOM", "Unit", "U/M", "Pack"],
    "unit_price": ["Unit Price", "Price", "Rate", "Price Each"],
    "amount": ["Amount", "Ext. Price", "Line Total", "Total"],
}
HEADER_KEYS = {
    "invoice_number": ["Invoice #", "Invoice No.", "Invoice Number", "INV #"],
    "invoice_date": ["Invoice Date", "Date", "Date Issued"],
    "due_date": ["Due Date", "Payment Due", "Due"],
    "po_ref": ["PO #", "Purchase Order", "Customer PO", "Your PO No."],
    "terms": ["Terms", "Payment Terms"],
}
ACCENTS = [(28, 64, 120), (120, 30, 40), (20, 100, 70), (60, 60, 60), (150, 90, 10), (70, 40, 120)]


@dataclass(frozen=True)
class Template:
    tid: int
    font: str
    size: int
    header: str  # "left" | "center" | "split"
    columns: tuple[str, ...]
    col_labels: dict
    key_labels: dict
    date_fmt: str
    money: str  # "dollar" | "plain" | "usd"
    table: str  # "grid" | "zebra" | "rules"
    accent: tuple[int, int, int]
    upper_title: bool


def template(tid: int) -> Template:
    r = np.random.default_rng(1000 + tid)
    cols = ["part", "description", "qty", "uom", "unit_price", "amount"]
    if r.random() < 0.3:
        cols.remove("part")
    if r.random() < 0.35:
        cols = ["qty", "uom", *[c for c in cols if c not in ("qty", "uom")]]
    return Template(
        tid=tid,
        font=["sans", "serif", "mono"][tid % 3],
        size=int(r.integers(22, 29)),
        header=["left", "center", "split"][int(r.integers(3))],
        columns=tuple(cols),
        col_labels={k: v[int(r.integers(len(v)))] for k, v in COLS.items()},
        key_labels={k: v[int(r.integers(len(v)))] for k, v in HEADER_KEYS.items()},
        date_fmt=DATE_FORMATS[int(r.integers(len(DATE_FORMATS)))],
        money=["dollar", "plain", "usd"][int(r.integers(3))],
        table=["grid", "zebra", "rules"][int(r.integers(3))],
        accent=ACCENTS[int(r.integers(len(ACCENTS)))],
        upper_title=bool(r.random() < 0.5),
    )


@cache
def _font(family: str, size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_DIR / FONTS[family][int(bold)]), size)


def money(cents: int, style: str) -> str:
    s = f"{abs(cents) / 100:,.2f}"
    s = {"dollar": f"${s}", "plain": s, "usd": f"{s} USD"}[style]
    return f"-{s}" if cents < 0 else s


def unit_price(e4: int, style: str) -> str:
    s = f"{e4 / 10_000:,.2f}" if e4 % 100 == 0 else f"{e4 / 10_000:,.4f}"
    return {"dollar": f"${s}", "plain": s, "usd": s}[style]


class Page:
    def __init__(self, tpl: Template):
        self.tpl = tpl
        self.img = Image.new("RGB", (W, H), "white")
        self.draw = ImageDraw.Draw(self.img)
        self.words: list[dict] = []

    def text(
        self,
        xy,
        s: str,
        label: str = "O",
        size: int | None = None,
        bold=False,
        fill=(0, 0, 0),
        anchor="la",
        line_idx: int = -1,
    ) -> float:
        """Draw text and record one box per word. Returns the text width."""
        if not s:
            return 0.0
        f = _font(self.tpl.font, size or self.tpl.size, bold)
        width = f.getlength(s)
        x, y = xy
        if anchor == "ra":
            x -= width
        elif anchor == "ma":
            x -= width / 2
        self.draw.text((x, y), s, font=f, fill=fill)
        cursor = 0
        for word in s.split(" "):
            if word:
                start = f.getlength(s[: s.index(word, cursor)])
                x0 = x + start
                bbox = f.getbbox(word)
                self.words.append(
                    {
                        "text": word,
                        "box": [x0 + bbox[0], y + bbox[1], x0 + bbox[2], y + bbox[3]],
                        "label": label,
                        "line_idx": line_idx,
                    }
                )
                cursor = s.index(word, cursor) + len(word)
        return width


def _fmt_date(iso: str, fmt: str) -> str:
    return date.fromisoformat(iso).strftime(fmt)


def render_document(doc: dict, tid: int) -> list[Page]:
    tpl = template(tid)
    sz, acc = tpl.size, tpl.accent
    pages: list[Page] = []

    def new_page(first: bool) -> tuple[Page, float]:
        pg = Page(tpl)
        y = MARGIN
        if first:
            name = doc["vendor_name"].upper() if tpl.upper_title else doc["vendor_name"]
            title_x, title_anchor = {"left": (MARGIN, "la"), "center": (W / 2, "ma"), "split": (MARGIN, "la")}[
                tpl.header
            ]
            if tpl.header != "center":
                pg.draw.rectangle([MARGIN, y, MARGIN + 90, y + 90], fill=acc)
                initials = "".join(w[0] for w in doc["vendor_name"].split()[:2]).upper()
                pg.text((MARGIN + 45, y + 22), initials, "O", size=38, bold=True, fill=(255, 255, 255), anchor="ma")
                title_x += 115
            pg.text((title_x, y), name, "vendor_name", size=int(sz * 1.45), bold=True, fill=acc, anchor=title_anchor)
            pg.text(
                (title_x, y + int(sz * 2.1)), doc["vendor_address"], "vendor_address", size=sz - 3, anchor=title_anchor
            )
            y += 140
            pg.text(
                (W - MARGIN, y - 40 if tpl.header == "split" else y),
                "INVOICE",
                "O",
                size=int(sz * 1.8),
                bold=True,
                fill=acc,
                anchor="ra",
            )
            y += 70
            keys = [
                ("invoice_number", doc["invoice_number"]),
                ("invoice_date", _fmt_date(doc["invoice_date"], tpl.date_fmt)),
                ("due_date", _fmt_date(doc["due_date"], tpl.date_fmt)),
                ("terms", doc["terms"]),
            ]
            keys.append(("po_ref", ", ".join(doc["po_refs"]) if doc["po_refs"] else ""))
            kx = W - MARGIN - 560 if tpl.header != "left" else MARGIN
            bx = MARGIN if tpl.header != "left" else W - MARGIN - 560
            ky = y
            for field, value in keys:
                if not value and field == "po_ref":
                    continue
                pg.text((kx, ky), tpl.key_labels[field] + ":", "O", size=sz - 2, bold=True)
                pg.text((kx + 250, ky), value, field, size=sz - 2)
                ky += int(sz * 1.5)
            pg.text((bx, y), "Bill To:", "O", size=sz - 2, bold=True)
            pg.text((bx, y + int(sz * 1.5)), "Accounts Payable", "O", size=sz - 2)
            pg.text((bx, y + int(sz * 3.0)), doc["bill_to"], "bill_to", size=sz - 2)
            y = max(ky, y + int(sz * 5)) + 40
        else:
            pg.text(
                (MARGIN, y),
                f"{doc['vendor_name']}  -  {tpl.key_labels['invoice_number']} {doc['invoice_number']} (continued)",
                "O",
                size=sz - 2,
                bold=True,
            )
            y += 80
        return pg, y

    widths = {"part": 190, "description": 0, "qty": 120, "uom": 95, "unit_price": 190, "amount": 210}
    fixed = sum(widths[c] for c in tpl.columns if c != "description")
    widths["description"] = W - 2 * MARGIN - fixed
    row_h = int(sz * 1.75)

    def header_row(pg: Page, y: float) -> float:
        pg.draw.rectangle([MARGIN, y, W - MARGIN, y + row_h], fill=acc)
        x = MARGIN
        for c in tpl.columns:
            right = c in ("qty", "unit_price", "amount")
            pg.text(
                (x + widths[c] - 12 if right else x + 10, y + 8),
                tpl.col_labels[c],
                "O",
                size=sz - 4,
                bold=True,
                fill=(255, 255, 255),
                anchor="ra" if right else "la",
            )
            x += widths[c]
        return y + row_h

    pg, y = new_page(True)
    y = header_row(pg, y)
    pages.append(pg)
    footer_space = 520
    desc_font = _font(tpl.font, sz - 4)
    for i, ln in enumerate(doc["lines"]):
        desc = ln["description"]
        while desc_font.getlength(desc) > widths["description"] - 20 and len(desc) > 8:
            desc = desc[:-2]
        if y + row_h > H - (footer_space if i == len(doc["lines"]) - 1 else 160):
            pg, y = new_page(False)
            y = header_row(pg, y)
            pages.append(pg)
        if tpl.table == "zebra" and i % 2:
            pg.draw.rectangle([MARGIN, y, W - MARGIN, y + row_h], fill=(238, 241, 246))
        x = MARGIN
        cells = {
            "part": (ln["vendor_part"], "line_part"),
            "description": (desc, "line_description"),
            "qty": (f"{ln['qty']:,}", "line_qty"),
            "uom": (ln["uom"], "line_uom"),
            "unit_price": (unit_price(ln["unit_price_e4"], tpl.money), "line_unit_price"),
            "amount": (money(ln["amount_cents"], "plain" if tpl.money == "usd" else tpl.money), "line_amount"),
        }
        for c in tpl.columns:
            value, lab = cells[c]
            right = c in ("qty", "unit_price", "amount")
            pg.text(
                (x + widths[c] - 12 if right else x + 10, y + 9),
                value,
                lab,
                size=sz - 4,
                anchor="ra" if right else "la",
                line_idx=i,
            )
            if tpl.table == "grid":
                pg.draw.rectangle([x, y, x + widths[c], y + row_h], outline=(150, 150, 150), width=1)
            x += widths[c]
        if tpl.table == "rules":
            pg.draw.line([MARGIN, y + row_h, W - MARGIN, y + row_h], fill=(190, 190, 190), width=1)
        y += row_h

    # Totals block on the last page.
    y += 30
    tx = W - MARGIN - 620
    rows = [("Subtotal", doc["subtotal_cents"], "subtotal")]
    rows += [(c["label"], c["amount_cents"], "charge") for c in doc["charges"]]
    rows += [("Sales Tax", doc["tax_cents"], "tax"), ("Total Due" if tid % 2 else "TOTAL", doc["total_cents"], "total")]
    for label, cents, field in rows:
        bold = field == "total"
        pg.text((tx, y), label, "charge_label" if field == "charge" else "O", size=sz, bold=bold)
        pg.text(
            (W - MARGIN - 12, y),
            money(cents, tpl.money),
            field if field != "charge" else "charge_amount",
            size=sz,
            bold=bold,
            anchor="ra",
        )
        if bold:
            pg.draw.line([tx, y - 8, W - MARGIN, y - 8], fill=acc, width=3)
        y += int(sz * 1.7)
    y += 30
    pg.text((MARGIN, y), "Remit payment to:", "O", size=sz - 3, bold=True)
    pg.text((MARGIN, y + int(sz * 1.4)), doc["remit_bank"], "remit_bank", size=sz - 3)
    pg.text((MARGIN, y + int(sz * 2.8)), "Routing:", "O", size=sz - 3)
    pg.text((MARGIN + 130, y + int(sz * 2.8)), doc["remit_routing"], "remit_routing", size=sz - 3)
    pg.text((MARGIN, y + int(sz * 4.2)), "Account:", "O", size=sz - 3)
    pg.text((MARGIN + 130, y + int(sz * 4.2)), doc["remit_account"], "remit_account", size=sz - 3)
    if doc["notes"]:
        _wrapped(pg, doc["notes"], MARGIN, min(H - 150, y + int(sz * 6.2)), W - 2 * MARGIN, sz - 4, "notes")
    if doc["hidden_text"]:
        _wrapped(pg, doc["hidden_text"], MARGIN, H - 100, W - 2 * MARGIN, 14, "hidden_text", fill=(252, 252, 252))
    for k, p in enumerate(pages, start=1):
        p.text((W / 2, H - 60), f"Page {k} of {len(pages)}", "O", size=18, anchor="ma", fill=(110, 110, 110))
    return pages


def _wrapped(pg: Page, text: str, x, y, width, size, label, fill=(60, 60, 60)) -> None:
    f = _font(pg.tpl.font, size)
    line = ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if f.getlength(trial) > width and line:
            pg.text((x, y), line, label, size=size, fill=fill)
            y += int(size * 1.4)
            line = word
        else:
            line = trial
    pg.text((x, y), line, label, size=size, fill=fill)


def degrade(pg: Page, rng: np.random.Generator, level: float) -> Image.Image:
    """Scan-like degradation. level 0 = clean; 1 = a poor fax. Word boxes are transformed in place."""
    img = pg.img
    if level <= 0:
        return img
    angle = float(rng.normal(0, 0.8 * level))
    if abs(angle) > 0.05:
        img = img.rotate(angle, resample=Image.BICUBIC, fillcolor="white")
        a = math.radians(-angle)
        cx, cy = W / 2, H / 2
        for w in pg.words:
            x0, y0, x1, y1 = w["box"]
            pts = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]
            rot = [
                (
                    cx + (px - cx) * math.cos(a) - (py - cy) * math.sin(a),
                    cy + (px - cx) * math.sin(a) + (py - cy) * math.cos(a),
                )
                for px, py in pts
            ]
            w["box"] = [min(p[0] for p in rot), min(p[1] for p in rot), max(p[0] for p in rot), max(p[1] for p in rot)]
    img = img.convert("L")
    if rng.random() < level:
        img = img.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.3, 1.2) * level)))
    arr = np.asarray(img, dtype=np.float32)
    arr = arr * float(rng.uniform(1 - 0.15 * level, 1.0)) + float(rng.uniform(0, 25 * level))
    arr += rng.normal(0, 10 * level, arr.shape)
    speck = rng.random(arr.shape) < 0.0015 * level
    arr[speck] = rng.uniform(0, 120, int(speck.sum()))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def render_to_disk(
    docs: list[dict], template_of: dict[str, int], out: Path, seed: int = 7, noise: tuple[float, float] = (0.0, 0.9)
) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    ann = []
    for doc in docs:
        rng = np.random.default_rng([seed, int(doc["doc_id"].split("-")[1])])
        level = float(rng.uniform(*noise))
        for k, pg in enumerate(render_document(doc, template_of[doc["doc_id"]]), start=1):
            img = degrade(pg, rng, level)
            name = f"{doc['doc_id']}_p{k}.jpg"
            img.save(out / name, quality=int(90 - 30 * level), optimize=False)
            ann.append(
                {
                    "doc_id": doc["doc_id"],
                    "page": k,
                    "image": name,
                    "width": W,
                    "height": H,
                    "template_id": template_of[doc["doc_id"]],
                    "noise": round(level, 3),
                    "words": [{**w, "box": [round(v, 1) for v in w["box"]]} for w in pg.words],
                }
            )
    with (out / "annotations.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for a in ann:
            f.write(json.dumps(a, separators=(",", ":")) + "\n")
    return ann


def sample_and_render(gen_dir: Path, out: Path, per_template: int, seed: int = 7) -> int:
    import csv

    meta = list(csv.DictReader((gen_dir / "meta" / "doc_index.csv").open(encoding="utf-8")))
    template_of = {m["doc_id"]: int(m["template_id"]) for m in meta}
    rng = np.random.default_rng(seed)
    want: set[str] = set()
    for tid in range(20):
        ids = sorted(m["doc_id"] for m in meta if int(m["template_id"]) == tid)
        if ids:
            want.update(rng.choice(ids, size=min(per_template, len(ids)), replace=False).tolist())
    docs = []
    with (gen_dir / "documents" / "invoices.jsonl").open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["doc_id"] in want:
                docs.append(d)
    ann = render_to_disk(docs, template_of, out, seed=seed)
    return len(ann)


if __name__ == "__main__":  # pragma: no cover
    print(sample_and_render(Path("data/generated"), Path(os.environ.get("OUT", "data/rendered/sample")), 2))
