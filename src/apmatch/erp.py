"""Synthetic ERP world: sites, vendors, vendor item lists, purchase orders and goods receipts.

Everything is integer cents (or dollars*10^4 for unit prices) and a single seeded RNG, so the
same seed writes byte-identical files.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np

from apmatch.catalogue import CATEGORY_NAMES, Sku

YEAR_START = date(2026, 1, 1)
MONTHS = 12
STREAM_START = date(2026, 7, 1)  # invoices arriving before this are "history"; after it, the live stream
APPROVAL_LIMIT_CENTS = 500_000  # invoices above $5,000 need a second approver
N_TEMPLATES = 20
UNSEEN_TEMPLATES = range(14, 20)  # only test-split vendors use these layouts

SITES = [
    # site_id, name, city, state, tax rate in basis points
    ("S01", "Main Plant", "Cincinnati", "OH", 780),
    ("S02", "East Distribution Center", "Columbus", "OH", 750),
    ("S03", "South Warehouse", "Louisville", "KY", 600),
    ("S04", "West Assembly", "Indianapolis", "IN", 700),
]

_NAME_A = [
    "Allied",
    "Summit",
    "Keystone",
    "Great Lakes",
    "Buckeye",
    "Tri-State",
    "Riverbend",
    "Pioneer",
    "Heartland",
    "Ironwood",
    "Crescent",
    "Northfield",
    "Bluegrass",
    "Lakeshore",
    "Redline",
    "Granite",
    "Midwest",
    "Union",
    "Frontier",
    "Harbor",
    "Prairie",
    "Sterling",
    "Liberty",
    "Cardinal",
    "Oakridge",
    "Ohio Valley",
    "Westgate",
    "Capstone",
    "Benchmark",
    "Precision",
    "Atlas",
    "Meridian",
    "Patriot",
    "Silverline",
    "Cornerstone",
    "Evergreen",
    "Hillcrest",
    "Maple Leaf",
    "Trident",
    "Vanguard",
]
_NAME_B = {
    "FST": ["Fastener", "Bolt & Nut", "Fastening Systems"],
    "PPE": ["Safety Supply", "Safety Products", "PPE"],
    "JAN": ["Janitorial Supply", "Sanitation", "Facility Supply"],
    "OFF": ["Office Products", "Business Supply"],
    "ELE": ["Electric Supply", "Electrical Distributors"],
    "PLB": ["Plumbing Supply", "Pipe & Valve"],
    "PKG": ["Packaging", "Box & Film", "Shipping Supply"],
    "MRO": ["Industrial Supply", "Tool & Supply", "MRO"],
}
_SUFFIX = ["Inc.", "LLC", "Co.", "Corp.", "Supply Co.", "Group"]
_CITIES = [
    ("Dayton", "OH"),
    ("Toledo", "OH"),
    ("Akron", "OH"),
    ("Lexington", "KY"),
    ("Covington", "KY"),
    ("Fort Wayne", "IN"),
    ("Evansville", "IN"),
    ("Pittsburgh", "PA"),
    ("Detroit", "MI"),
    ("Chicago", "IL"),
    ("Nashville", "TN"),
    ("Charleston", "WV"),
    ("St. Louis", "MO"),
    ("Milwaukee", "WI"),
]
_BANKS = [
    "First Midland Bank",
    "Commerce Trust Bank",
    "Ohio River Savings",
    "Lakeview National Bank",
    "Heritage Federal Bank",
    "Pinnacle Business Bank",
    "Old Mill Bank & Trust",
    "Crossroads Credit Union",
]
PHRASING_STYLES = [
    "verbatim",
    "upper_abbrev",
    "size_first",
    "part_terse",
    "lower_plain",
]
INVOICE_NO_STYLES = [
    "INV-{n:06d}",
    "{n}",
    "{p}/{y}/{n:04d}",
    "{p}{n:05d}",
    "IN{y2}-{n:05d}",
]
TERMS = [("Net 30", 30), ("Net 45", 45), ("Net 60", 60), ("2/10 Net 30", 30)]


@dataclass
class Vendor:
    vendor_id: str
    name: str
    categories: list[str]
    city: str
    state: str
    terms: str
    terms_days: int
    template_id: int
    split: str
    phrasing: str
    billing_uom: str  # "purchase" (bill in the PO's unit), "base" (bill each), "mixed"
    invoice_no_style: str
    inv_prefix: str
    consolidates: bool  # one invoice per week covering several POs
    activity: float  # mean POs per month
    price_factor: float
    created: date
    items: list[str] = field(default_factory=list)


@dataclass
class POLine:
    line_no: int
    sku_id: str
    uom: str
    qty: int
    unit_price_e4: int  # per PO unit, whole cents


@dataclass
class PurchaseOrder:
    po_number: str
    vendor_id: str
    site_id: str
    po_date: date
    freight_terms: str  # "prepaid" | "prepay_add"
    freight_allowance_cents: int
    tax_exempt: bool
    lines: list[POLine]
    receipts: list[tuple[date, dict[int, int]]] = field(default_factory=list)  # (date, {line_no: qty})


def stable_hash(*parts: object) -> int:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:12], 16)


def vendor_part_number(vendor: Vendor, sku_id: str) -> str:
    return f"{vendor.inv_prefix}-{stable_hash(vendor.vendor_id, sku_id) % 900000 + 100000}"


def build_vendors(rng: np.random.Generator, skus: list[Sku], n: int = 300) -> list[Vendor]:
    by_cat: dict[str, list[str]] = {}
    for s in skus:
        by_cat.setdefault(s.attrs["category"], []).append(s.sku_id)
    cats = sorted(CATEGORY_NAMES)
    vendors, used = [], set()
    splits = rng.permutation(
        np.array(["train"] * int(n * 0.6) + ["cal"] * int(n * 0.2) + ["test"] * (n - int(n * 0.6) - int(n * 0.2)))
    )
    for i in range(n):
        main = cats[int(rng.integers(len(cats)))]
        extra = [c for c in cats if c != main and rng.random() < 0.18]
        while True:
            first = _NAME_A[int(rng.integers(len(_NAME_A)))]
            second = _NAME_B[main][int(rng.integers(len(_NAME_B[main])))]
            name = f"{first} {second} {_SUFFIX[int(rng.integers(len(_SUFFIX)))]}"
            if name not in used:
                used.add(name)
                break
        city, state = _CITIES[int(rng.integers(len(_CITIES)))]
        terms, days = TERMS[int(rng.integers(len(TERMS)))]
        split = str(splits[i])
        if split == "test" and rng.random() < 0.55:
            template = int(rng.choice(list(UNSEEN_TEMPLATES)))
        else:
            template = int(rng.integers(UNSEEN_TEMPLATES.start))
        pool = by_cat[main] + [s for c in extra for s in by_cat[c]]
        k = int(min(len(pool), rng.integers(25, 90)))
        items = sorted(rng.choice(pool, size=k, replace=False).tolist())
        initials = "".join(w[0] for w in name.split()[:2]).upper()
        vendors.append(
            Vendor(
                vendor_id=f"V{i + 1:04d}",
                name=name,
                categories=[main, *extra],
                city=city,
                state=state,
                terms=terms,
                terms_days=days,
                template_id=template,
                split=split,
                phrasing=PHRASING_STYLES[int(rng.integers(len(PHRASING_STYLES)))],
                billing_uom=str(rng.choice(["purchase", "base", "mixed"], p=[0.7, 0.15, 0.15])),
                invoice_no_style=INVOICE_NO_STYLES[int(rng.integers(len(INVOICE_NO_STYLES)))],
                inv_prefix=initials + str(int(rng.integers(10, 99))),
                consolidates=bool(rng.random() < 0.08),
                activity=float(np.clip(rng.lognormal(np.log(3.6), 0.6), 0.5, 18)),
                price_factor=float(rng.uniform(0.88, 1.12)),
                created=YEAR_START - timedelta(days=int(rng.integers(200, 4000))),
                items=items,
            )
        )
    return vendors


def contract_price_e4(vendor: Vendor, sku: Sku, uom_qty: int) -> int:
    """Agreed price per purchase unit, whole cents (stored in e4)."""
    noise = 0.97 + (stable_hash("price", vendor.vendor_id, sku.sku_id) % 600) / 10_000
    cents = round(sku.base_price_e4 * uom_qty * vendor.price_factor * noise / 100)
    return max(1, cents) * 100


def build_bank_accounts(rng: np.random.Generator, vendors: list[Vendor]) -> list[dict]:
    rows = []
    for v in vendors:
        n_changes = 1 if rng.random() < 0.08 else 0
        start = v.created
        change_dates = sorted(YEAR_START + timedelta(days=int(rng.integers(30, 330))) for _ in range(n_changes))
        bounds = [start, *change_dates]
        for j, frm in enumerate(bounds):
            to = bounds[j + 1] - timedelta(days=1) if j + 1 < len(bounds) else None
            rows.append(
                {
                    "vendor_id": v.vendor_id,
                    "account_id": f"{v.vendor_id}-A{j + 1}",
                    "bank_name": _BANKS[int(rng.integers(len(_BANKS)))],
                    "routing_number": f"{int(rng.integers(10**8, 10**9)):09d}",
                    "account_number": f"{int(rng.integers(10**9, 10**10))}",
                    "valid_from": frm.isoformat(),
                    "valid_to": to.isoformat() if to else "",
                }
            )
    return rows


def build_purchase_orders(rng: np.random.Generator, vendors: list[Vendor], skus: dict[str, Sku]) -> list[PurchaseOrder]:
    pos: list[PurchaseOrder] = []
    seq = 400000
    for v in vendors:
        for m in range(MONTHS):
            month_start = date(2026, m + 1, 1)
            for _ in range(int(rng.poisson(v.activity))):
                seq += int(rng.integers(1, 4))
                po_date = month_start + timedelta(days=int(rng.integers(0, 28)))
                n_lines = int(min(12, 1 + rng.geometric(0.35)))
                chosen = rng.choice(v.items, size=min(n_lines, len(v.items)), replace=False)
                lines = []
                for ln, sku_id in enumerate(sorted(chosen.tolist()), start=1):
                    sku = skus[sku_id]
                    uom, uom_qty = sku.uoms[0]
                    unit_value = sku.base_price_e4 * uom_qty / 10_000
                    hi = max(2, int(400 / max(unit_value, 1)))  # bigger quantities of cheap items
                    qty = int(min(hi, 1 + rng.zipf(1.9))) * (
                        int(rng.choice([1, 1, 1, 2, 5, 10])) if unit_value < 60 else 1
                    )
                    lines.append(
                        POLine(
                            ln,
                            sku_id,
                            uom,
                            max(1, qty),
                            contract_price_e4(v, sku, uom_qty),
                        )
                    )
                prepay_add = rng.random() < 0.3
                pos.append(
                    PurchaseOrder(
                        po_number=f"PO-{seq}",
                        vendor_id=v.vendor_id,
                        site_id=SITES[int(rng.integers(len(SITES)))][0],
                        po_date=po_date,
                        freight_terms="prepay_add" if prepay_add else "prepaid",
                        freight_allowance_cents=int(rng.integers(15, 160)) * 100 if prepay_add else 0,
                        tax_exempt=bool(rng.random() < 0.2),
                        lines=lines,
                    )
                )
    pos.sort(key=lambda p: (p.po_date, p.po_number))
    for po in pos:
        _receive(rng, po)
    return pos


def _receive(rng: np.random.Generator, po: PurchaseOrder) -> None:
    first = po.po_date + timedelta(days=int(rng.integers(2, 16)))
    r = rng.random()
    full = {ln.line_no: ln.qty for ln in po.lines}
    if r < 0.80 or all(q == 1 for q in full.values()):
        po.receipts = [(first, full)]
        return
    part = {}
    for ln in po.lines:
        part[ln.line_no] = int(rng.integers(0, ln.qty)) if ln.qty > 1 and rng.random() < 0.7 else ln.qty
    if sum(part.values()) == 0:
        part[po.lines[0].line_no] = po.lines[0].qty
    part = {k: q for k, q in part.items() if q > 0}
    po.receipts = [(first, part)]
    if r < 0.92:  # remainder arrives later; otherwise the PO is short-closed
        rest = {k: full[k] - part.get(k, 0) for k in full if full[k] - part.get(k, 0) > 0}
        if rest:
            po.receipts.append((first + timedelta(days=int(rng.integers(5, 21))), rest))
