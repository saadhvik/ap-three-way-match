"""Week 3: line-item matching pieces."""

from __future__ import annotations

import pytest

from apmatch.linematch import attribute_agreement, attributes, normalise, resolve_uom


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('HHCS 1/2"-13x2" ZN PLTD', {("dim", "0.5"), ("pitch", "13"), ("dim", "2")}),
        ("Hex Cap Screw, Zinc Plated Steel, 1/2-13 x 2 in", {("dim", "0.5"), ("pitch", "13"), ("dim", "2")}),
        ('FLAP DISC 4.5" X 7/8" 36 GRIT', {("dim", "4.5"), ("dim", "0.875"), ("grit", "36")}),
        (
            "Flap Disc, Zirconia, Type 29, 4-1/2 in x 7/8 in, 60 Grit",
            {("dim", "4.5"), ("dim", "0.875"), ("grit", "60"), ("type", "29")},
        ),
        ("NITRILE GLOVE 5 MIL BLUE LARGE", {("mil", "5")}),
        ("COPY PAPER 8.5X11 20LB 94 BRIGHT", {("dim", "8.5"), ("dim", "11"), ("lb", "20"), ("bright", "94")}),
    ],
)
def test_attributes(text, expected):
    assert attributes(text) == expected


def test_abbreviations_and_glued_tokens():
    assert normalise("HHCS 1/2-13X2 ZP") == "HEX CAP SCREW 1/2-13 X 2 ZINC PLATED"


def test_near_miss_conflicts():
    conflicts, _ = attribute_agreement(
        "FLAP DISC 4.5 40 GRIT ZIRC", "Flap Disc, Zirconia, Type 29, 4-1/2 in x 7/8 in, 60 Grit"
    )
    assert conflicts >= 1
    conflicts, agree = attribute_agreement("HHCS 1/2-13 X 2 ZP", "Hex Cap Screw, Zinc Plated Steel, 1/2-13 x 2 in")
    assert conflicts == 0 and agree == 3


@pytest.mark.parametrize(
    ("uom", "text", "expected"),
    [
        ("BX50", "HEX CAP SCREW", 50),
        ("C/100", "WASHER", 100),
        ("BX", "HHCS 1/2 ZN 50/BX", 50),
        ("BX", "HEX CAP SCREW (25 PC)", 25),
        ("BOX", "HEX CAP SCREW", 100),
        ("EACH", "TAPE MEASURE", 1),
        ("REEL", "THHN 12 AWG", 500),
        ("M", "THHN 12 AWG", 1000),
    ],
)
def test_resolve_uom(uom, text, expected):
    sku_uoms = {"EA": 1, "BX": 100, "CS": 1000, "FT": 1, "RL": 500}
    assert resolve_uom(uom, text, sku_uoms) == expected
