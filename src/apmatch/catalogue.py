"""Internal ERP item catalogue.

Every SKU has one base unit (EA, SHT, FT, ...) and one or more purchase units with a fixed
base-unit quantity (BX of 100, CS of 10 BX = 1,000 EA, ...). Prices are per base unit in
1/10,000 of a dollar ("e4"), so a $0.0375 screw is stored as 375 without float drift.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np

UNC_TPI = {"1/4": 20, "5/16": 18, "3/8": 16, "1/2": 13, "5/8": 11, "3/4": 10}
FRACTIONS = {
    "1/4": 0.25,
    "5/16": 0.3125,
    "3/8": 0.375,
    "1/2": 0.5,
    "5/8": 0.625,
    "3/4": 0.75,
}


@dataclass(frozen=True)
class Sku:
    sku_id: str
    family: str
    description: str
    base_uom: str
    uoms: tuple[tuple[str, int], ...]  # (uom, base units per uom); first is the default purchase unit
    base_price_e4: int  # list price per base unit, dollars * 10^4
    attrs: dict = field(default_factory=dict, compare=False, hash=False)


def _frac(text: str) -> float:
    """'1-1/2' -> 1.5, '3/8' -> 0.375, '2' -> 2.0"""
    total = 0.0
    for part in text.split("-"):
        num, _, den = part.partition("/")
        total += float(num) / float(den) if den else float(num)
    return total


def _round_e4(x: float) -> int:
    return max(1, round(x * 10_000))


def _fastener(rng, out):
    for kind, mats, sizes, lens in [
        (
            "Hex Cap Screw",
            ["Zinc Plated Steel", "18-8 Stainless Steel", "Grade 8 Yellow Zinc Steel"],
            ["1/4", "5/16", "3/8", "1/2", "5/8", "3/4"],
            ["1", "1-1/2", "2", "3", "4"],
        ),
        (
            "Carriage Bolt",
            ["Zinc Plated Steel", "Hot-Dip Galvanized Steel"],
            ["1/4", "5/16", "3/8", "1/2"],
            ["2", "3", "4", "6"],
        ),
    ]:
        for mat, d, ln in product(mats, sizes, lens):
            dia = FRACTIONS[d]
            per = 100 if dia <= 0.375 else (50 if dia <= 0.5 else 25)
            mult = {
                "Zinc Plated Steel": 1.0,
                "18-8 Stainless Steel": 2.6,
                "Grade 8 Yellow Zinc Steel": 1.7,
                "Hot-Dip Galvanized Steel": 1.4,
            }[mat]
            length = _frac(ln)
            price = 0.04 * (dia / 0.25) ** 1.6 * (0.6 + 0.4 * length) * mult
            out.append(
                (
                    "FST",
                    kind,
                    f"{kind}, {mat}, {d}-{UNC_TPI[d]} x {ln} in"
                    if kind == "Hex Cap Screw"
                    else f"{kind}, {mat}, {d} in x {ln} in",
                    "EA",
                    [("BX", per), ("CS", per * 10)],
                    price,
                    {"kind": kind, "material": mat, "diameter": d, "length": ln},
                )
            )
    for kind, mats, sizes in [
        (
            "Hex Nut",
            ["Zinc Plated Steel", "18-8 Stainless Steel", "Grade 8 Yellow Zinc Steel"],
            list(FRACTIONS),
        ),
        ("Flat Washer", ["Zinc Plated Steel", "18-8 Stainless Steel"], list(FRACTIONS)),
        (
            "Split Lock Washer",
            ["Zinc Plated Steel", "18-8 Stainless Steel"],
            list(FRACTIONS),
        ),
        (
            "Nylon Insert Lock Nut",
            ["Zinc Plated Steel", "18-8 Stainless Steel"],
            list(FRACTIONS),
        ),
    ]:
        for mat, d in product(mats, sizes):
            dia = FRACTIONS[d]
            per = 100 if dia <= 0.5 else 50
            mult = 2.5 if "Stainless" in mat else (1.6 if "Grade 8" in mat else 1.0)
            out.append(
                (
                    "FST",
                    kind,
                    f"{kind}, {mat}, {d} in",
                    "EA",
                    [("BX", per), ("CS", per * 10)],
                    0.018 * (dia / 0.25) ** 1.4 * mult,
                    {"kind": kind, "material": mat, "diameter": d},
                )
            )
    for gauge, ln, head in product(
        ["#6", "#8", "#10", "#12"],
        ["1", "1-1/4", "1-5/8", "2", "2-1/2", "3"],
        ["Flat Head Phillips", "Pan Head Phillips", "Flat Head Torx"],
    ):
        out.append(
            (
                "FST",
                "Wood Screw",
                f"Wood Screw, {head}, Zinc Plated, {gauge} x {ln} in",
                "EA",
                [("BX", 100), ("CS", 1000)],
                0.03 + 0.004 * int(gauge[1:]) + 0.01 * len(ln),
                {"kind": "Wood Screw", "gauge": gauge, "length": ln, "head": head},
            )
        )
    for d, ln in product(["1/4", "3/8", "1/2"], ["2-1/4", "3", "3-3/4", "5"]):
        out.append(
            (
                "FST",
                "Wedge Anchor",
                f"Wedge Anchor, Zinc Plated Steel, {d} in x {ln} in",
                "EA",
                [("BX", 50), ("CS", 500)],
                0.35 * (FRACTIONS[d] / 0.25) ** 1.3,
                {"diameter": d, "length": ln},
            )
        )


def _ppe(rng, out):
    for size, mil, color in product(["S", "M", "L", "XL"], [4, 6, 8], ["Blue", "Black"]):
        out.append(
            (
                "PPE",
                "Nitrile Gloves",
                f"Disposable Nitrile Gloves, Powder-Free, {mil} mil, {color}, Size {size}",
                "EA",
                [("BX", 100), ("CS", 1000)],
                0.06 + 0.012 * mil,
                {"size": size, "mil": mil, "color": color},
            )
        )
    for lens, frame in product(["Clear", "Gray", "Indoor/Outdoor Mirror", "Amber"], ["Black", "Blue", "Clear"]):
        out.append(
            (
                "PPE",
                "Safety Glasses",
                f"Safety Glasses, Anti-Fog, {lens} Lens, {frame} Frame, ANSI Z87.1",
                "EA",
                [("EA", 1), ("BX", 12)],
                3.1 + (0.9 if "Mirror" in lens else 0),
                {"lens": lens},
            )
        )
    for nrr, corded in product([29, 32, 33], ["Uncorded", "Corded"]):
        out.append(
            (
                "PPE",
                "Ear Plugs",
                f"Foam Ear Plugs, NRR {nrr} dB, {corded}",
                "PR",
                [("BX", 200), ("CS", 2000)],
                0.09 + (0.15 if corded == "Corded" else 0),
                {"nrr": nrr},
            )
        )
    for size, cls in product(["S/M", "L/XL", "2XL/3XL", "4XL/5XL"], ["Class 2", "Class 3"]):
        out.append(
            (
                "PPE",
                "Hi-Vis Vest",
                f"High Visibility Safety Vest, ANSI {cls}, Lime, Size {size}",
                "EA",
                [("EA", 1), ("CS", 50)],
                6.5 + (5 if cls == "Class 3" else 0),
                {"size": size},
            )
        )
    for size, cut in product(["S", "M", "L", "XL", "2XL"], ["A2", "A4"]):
        out.append(
            (
                "PPE",
                "Cut Gloves",
                f"Cut Resistant Gloves, ANSI {cut}, PU Palm Coated, Size {size}",
                "PR",
                [("DZ", 12), ("CS", 144)],
                2.4 + (1.8 if cut == "A4" else 0),
                {"size": size, "cut": cut},
            )
        )


def _janitorial(rng, out):
    for gal, mil, color in product([13, 33, 45, 55, 60], [0.9, 1.5, 2.0], ["Black", "Clear"]):
        per = 100 if gal >= 45 else 250 if gal == 33 else 500
        out.append(
            (
                "JAN",
                "Trash Liner",
                f"Trash Can Liner, {gal} gal, {mil} mil, {color}",
                "EA",
                [("CS", per)],
                0.05 * (gal / 13) ** 0.8 * mil,
                {"gallons": gal, "mil": mil, "color": color},
            )
        )
    for kind, ply, sheets, per in [
        ("Paper Towel Roll, Hardwound", 1, 800, 6),
        ("Paper Towel Roll, Hardwound", 1, 600, 12),
        ("Multifold Paper Towel", 1, 250, 16),
        ("Toilet Tissue, Standard Roll", 2, 500, 96),
        ("Toilet Tissue, Jumbo Roll", 2, 1000, 12),
        ("Facial Tissue, Flat Box", 2, 100, 30),
    ]:
        for color in ["White", "Natural"]:
            out.append(
                (
                    "JAN",
                    kind.split(",")[0],
                    f"{kind}, {ply}-Ply, {sheets} {'ft' if 'Hardwound' in kind else 'sheets'}, {color}",
                    "RL" if "Roll" in kind else "PK",
                    [("CS", per)],
                    1.1 + sheets / 400,
                    {"sheets": sheets},
                )
            )
    for kind, size, per in [
        ("All-Purpose Cleaner, Concentrate", "1 gal", 4),
        ("Glass Cleaner, Ready-to-Use", "32 oz", 12),
        ("Disinfectant Cleaner, Quaternary", "1 gal", 4),
        ("Hand Soap, Foaming", "1000 mL", 6),
        ("Hand Sanitizer, Gel, 70% Alcohol", "1000 mL", 6),
        ("Floor Finish, High Gloss", "5 gal", 1),
        ("Degreaser, Heavy Duty", "1 gal", 4),
        ("Neutral Floor Cleaner", "1 gal", 4),
    ]:
        out.append(
            (
                "JAN",
                kind.split(",")[0],
                f"{kind}, {size}",
                "EA",
                [("CS", per), ("EA", 1)],
                9.0 if "gal" in size else 5.5,
                {"size": size},
            )
        )


def _office(rng, out):
    for lb, bright, size in product([20, 24, 28], [92, 96, 98], ["8.5 x 11 in", "8.5 x 14 in", "11 x 17 in"]):
        out.append(
            (
                "OFF",
                "Copy Paper",
                f"Multipurpose Copy Paper, {size}, {lb} lb, {bright} Bright, White",
                "SHT",
                [("RM", 500), ("CS", 5000)],
                0.009 * lb / 20 * (1.6 if "17" in size else 1.2 if "14" in size else 1),
                {"lb": lb, "brightness": bright, "size": size},
            )
        )
    for kind, sizes, per in [
        ("Binder Clip", ["Small", "Medium", "Large"], 12),
        ("Ballpoint Pen, Medium Point", ["Black", "Blue", "Red"], 12),
        (
            "Sticky Notes",
            ["3 x 3 in Yellow", "3 x 5 in Yellow", "3 x 3 in Assorted"],
            12,
        ),
        ("File Folder, Letter, 1/3 Cut", ["Manila", "Assorted Colors"], 100),
        ("Hanging File Folder, Letter", ["Green", "Assorted Colors"], 25),
        ("Gel Pen, 0.7 mm", ["Black", "Blue"], 12),
        ("Permanent Marker, Fine", ["Black", "Assorted"], 12),
    ]:
        for s in sizes:
            out.append(
                (
                    "OFF",
                    kind.split(",")[0],
                    f"{kind}, {s}",
                    "EA",
                    [("DZ" if per == 12 else "BX", per)],
                    0.4 if per >= 25 else 0.9,
                    {"variant": s},
                )
            )
    for size, cap in product(["AA", "AAA", "C", "D", "9V"], ["Alkaline", "Lithium"]):
        out.append(
            (
                "OFF",
                "Battery",
                f"Battery, {cap}, {size}",
                "EA",
                [("PK", 24 if size in ("AA", "AAA") else 12), ("CS", 144)],
                (0.55 if size in ("AA", "AAA") else 1.4) * (2.8 if cap == "Lithium" else 1),
                {"size": size, "chem": cap},
            )
        )


def _electrical(rng, out):
    for awg, color in product([14, 12, 10, 8], ["Black", "White", "Red", "Green", "Blue", "Yellow"]):
        out.append(
            (
                "ELE",
                "THHN Wire",
                f"THHN/THWN-2 Building Wire, {awg} AWG, Solid Copper, {color}",
                "FT",
                [("RL", 500), ("RL2500", 2500)],
                0.11 * (14 / awg) ** 2.4,
                {"awg": awg, "color": color},
            )
        )
    for ln, color in product(["4", "8", "11", "14"], ["Black UV", "Natural"]):
        out.append(
            (
                "ELE",
                "Cable Tie",
                f"Nylon Cable Tie, {ln} in, 50 lb Tensile, {color}",
                "EA",
                [("PK", 100), ("CS", 1000)],
                0.012 * int(ln) ** 0.9,
                {"length": ln, "color": color},
            )
        )
    for kind, size in product(["EMT Conduit", "PVC Conduit, Schedule 40"], ["1/2", "3/4", "1", "1-1/4"]):
        out.append(
            (
                "ELE",
                kind.split(",")[0],
                f"{kind}, {size} in Trade Size, 10 ft",
                "EA",
                [("EA", 1), ("BDL", 10)],
                7.5 * (1 + 0.6 * ["1/2", "3/4", "1", "1-1/4"].index(size)),
                {"size": size},
            )
        )
    for kind, amps in product(
        [
            "Duplex Receptacle, Tamper Resistant",
            "GFCI Receptacle",
            "Single Pole Toggle Switch",
        ],
        [15, 20],
    ):
        out.append(
            (
                "ELE",
                kind.split(",")[0],
                f"{kind}, {amps} A, 125 V, White",
                "EA",
                [("EA", 1), ("BX", 10)],
                16.0 if "GFCI" in kind else 1.9,
                {"amps": amps},
            )
        )


def _plumbing(rng, out):
    sizes = ["1/2", "3/4", "1", "1-1/4", "1-1/2", "2", "3", "4"]
    for i, s in enumerate(sizes):
        out.append(
            (
                "PLB",
                "PVC Pipe",
                f"PVC Pipe, Schedule 40, Plain End, {s} in x 10 ft",
                "EA",
                [("EA", 1), ("BDL", 10)],
                3.2 * 1.45**i,
                {"size": s},
            )
        )
        for fit in ["90 Degree Elbow", "45 Degree Elbow", "Tee", "Coupling", "Cap"]:
            out.append(
                (
                    "PLB",
                    "PVC Fitting",
                    f"PVC Fitting, Schedule 40, {fit}, Slip, {s} in",
                    "EA",
                    [("EA", 1), ("BX", 25)],
                    0.45 * 1.5**i,
                    {"size": s, "fitting": fit},
                )
            )
    for s, kind in product(["1/2", "3/4", "1"], ["Ball Valve, Brass, Full Port", "Gate Valve, Bronze"]):
        out.append(
            (
                "PLB",
                kind.split(",")[0],
                f"{kind}, {s} in FNPT",
                "EA",
                [("EA", 1)],
                14 * (1 + ["1/2", "3/4", "1"].index(s)),
                {"size": s},
            )
        )


def _packaging(rng, out):
    for (ln, w, h), wall in product(
        [
            (8, 6, 4),
            (10, 8, 6),
            (12, 10, 8),
            (12, 12, 12),
            (16, 12, 10),
            (18, 18, 16),
            (20, 20, 20),
            (24, 18, 18),
        ],
        ["32 ECT", "44 ECT"],
    ):
        out.append(
            (
                "PKG",
                "Corrugated Box",
                f"Corrugated Shipping Box, {ln} x {w} x {h} in, {wall}, Kraft",
                "EA",
                [("BDL", 25)],
                0.004 * (ln * w + w * h + ln * h) * (1.3 if wall == "44 ECT" else 1),
                {"dims": f"{ln}x{w}x{h}", "wall": wall},
            )
        )
    for width, length, gauge in product([15, 18, 20], [1000, 1500], [60, 80]):
        out.append(
            (
                "PKG",
                "Stretch Film",
                f"Hand Stretch Film, {width} in x {length} ft, {gauge} Gauge, Clear",
                "RL",
                [("CS", 4), ("RL", 1)],
                0.000016 * width * length * gauge,
                {"width": width, "gauge": gauge},
            )
        )
    for width, length in product([2, 3], [55, 110]):
        out.append(
            (
                "PKG",
                "Packing Tape",
                f"Carton Sealing Tape, Acrylic, {width} in x {length} yd, Clear",
                "RL",
                [("CS", 36)],
                0.02 * width * length,
                {"width": width, "length": length},
            )
        )


def _mro(rng, out):
    for kind, size, per in [
        ("Multi-Purpose Lubricant, Aerosol", "11 oz", 12),
        ("Penetrating Oil, Aerosol", "12 oz", 12),
        ("White Lithium Grease, Aerosol", "10 oz", 12),
        ("Silicone Spray Lubricant", "11 oz", 12),
        ("Contact Cleaner, Aerosol", "11 oz", 12),
        ("Marking Paint, Inverted, Fluorescent Orange", "17 oz", 12),
        ("Hydraulic Oil, AW 46", "5 gal", 1),
        ("Gear Oil, 80W-90", "1 qt", 12),
    ]:
        out.append(
            (
                "MRO",
                kind.split(",")[0],
                f"{kind}, {size}",
                "EA",
                [("CS", per), ("EA", 1)],
                48.0 if "5 gal" in size else 6.2,
                {"size": size},
            )
        )
    fr = ["1/8", "3/16", "1/4", "5/16", "3/8", "1/2"]
    for d, coat in product(fr, ["Black Oxide", "Cobalt"]):
        out.append(
            (
                "MRO",
                "Drill Bit",
                f"Jobber Drill Bit, High Speed Steel, {coat}, {d} in",
                "EA",
                [("PK", 6), ("EA", 1)],
                (1.2 + 3 * _frac(d)) * (2.4 if coat == "Cobalt" else 1),
                {"diameter": d, "coat": coat},
            )
        )
    for grit, dia in product([36, 60, 80, 120], [4.5, 7]):
        out.append(
            (
                "MRO",
                "Flap Disc",
                f"Flap Disc, Zirconia, Type 29, {dia} in x 7/8 in Arbor, {grit} Grit",
                "EA",
                [("BX", 10), ("EA", 1)],
                3.6 if dia == 4.5 else 7.9,
                {"grit": grit, "diameter": dia},
            )
        )
    for ln, cap in product(["16 ft", "25 ft", "30 ft"], ["Standard", "Magnetic Tip"]):
        out.append(
            (
                "MRO",
                "Tape Measure",
                f"Tape Measure, {ln}, {cap}",
                "EA",
                [("EA", 1), ("BX", 6)],
                9 + int(ln.split()[0]) * 0.3 + (4 if cap != "Standard" else 0),
                {"length": ln},
            )
        )


FAMILIES = [
    _fastener,
    _ppe,
    _janitorial,
    _office,
    _electrical,
    _plumbing,
    _packaging,
    _mro,
]
CATEGORY_NAMES = {
    "FST": "Fasteners",
    "PPE": "Safety & PPE",
    "JAN": "Janitorial",
    "OFF": "Office",
    "ELE": "Electrical",
    "PLB": "Plumbing",
    "PKG": "Packaging",
    "MRO": "MRO & Tools",
}


def build_catalogue(seed: int) -> list[Sku]:
    rng = np.random.default_rng(seed)
    rows: list = []
    for fam in FAMILIES:
        fam(rng, rows)
    skus, counters = [], {}
    for cat, family, desc, base, uoms, price, attrs in rows:
        counters[cat] = counters.get(cat, 0) + 1
        # Deterministic +/-8% list-price jitter so prices aren't a pure formula of the attributes.
        price = price * float(rng.uniform(0.92, 1.08))
        skus.append(
            Sku(
                f"{cat}-{counters[cat]:05d}",
                family,
                desc,
                base,
                tuple(uoms),
                _round_e4(price),
                {"category": cat, **attrs},
            )
        )
    return skus
