"""Line-item matching: vendor wording -> catalogue SKU, and billed unit -> base units per unit.

Pieces:
- normalise(): uppercase, split glued tokens ("1/2-13X2"), expand standard trade abbreviations.
  The abbreviation list is a generic one written for this module, not the generator's list.
- BM25 over catalogue descriptions (lexical retrieval).
- attributes(): sizes, threads, gauges, grits, mils, weights, gallons, brightness. A candidate that
  lacks an attribute the vendor text states is penalised; this is what lets the matcher abstain on
  near misses such as "Grade 5" when only Grade 8 is stocked.
- resolve_uom(): billed unit code + pack counts in the text -> base units per billed unit, using the
  catalogue's UoM table.
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ABBREV = {
    "HHCS": "HEX CAP SCREW", "HCS": "HEX CAP SCREW", "HX": "HEX", "HD": "HEAD", "SCR": "SCREW", "SCRW": "SCREW",
    "WSHR": "WASHER", "WSH": "WASHER", "FLT": "FLAT", "LK": "LOCK", "NUT": "NUT", "BLT": "BOLT", "CARR": "CARRIAGE",
    "ZP": "ZINC PLATED", "ZN": "ZINC", "ZNC": "ZINC", "PLTD": "PLATED", "YZ": "YELLOW ZINC", "SS": "STAINLESS STEEL",
    "STL": "STEEL", "GR": "GRADE", "GR5": "GRADE 5", "GR8": "GRADE 8", "PHIL": "PHILLIPS", "PH": "PHILLIPS",
    "FH": "FLAT HEAD", "PN": "PAN", "WD": "WOOD", "MACH": "MACHINE", "THD": "THREADED", "ANCH": "ANCHOR",
    "NIT": "NITRILE", "GLV": "GLOVE", "GLVS": "GLOVES", "LG": "LARGE", "LRG": "LARGE", "MED": "MEDIUM",
    "SM": "SMALL", "XL": "X-LARGE", "BLK": "BLACK", "WHT": "WHITE", "BLU": "BLUE", "RD": "RED", "GRN": "GREEN",
    "CLR": "CLEAR", "YEL": "YELLOW", "PPR": "PAPER", "LTR": "LETTER 8.5 X 11", "LGL": "LEGAL 8.5 X 14",
    "BRT": "BRIGHT", "BRITE": "BRIGHT", "RECYC": "RECYCLED", "LNR": "LINER", "GAL": "GAL", "BLDG": "BUILDING",
    "SOL": "SOLID", "STR": "STRANDED", "CU": "COPPER", "RECEPT": "RECEPTACLE", "RCPT": "RECEPTACLE",
    "TR": "TAMPER RESISTANT", "SCH": "SCHEDULE", "ELB": "ELBOW", "ELL": "ELBOW", "CPLG": "COUPLING",
    "BV": "BALL VALVE", "FP": "FULL PORT", "BRS": "BRASS", "COND": "CONDUIT", "HSS": "HIGH SPEED STEEL",
    "BLK OX": "BLACK OXIDE", "OX": "OXIDE", "ZIRC": "ZIRCONIA", "ZR": "ZIRCONIA", "T29": "TYPE 29", "T27": "TYPE 27",
    "CORR": "CORRUGATED", "STRCH": "STRETCH", "GA": "GAUGE", "DISINF": "DISINFECTANT", "CLNR": "CLEANER",
    "NYLOK": "NYLON INSERT LOCK NUT", "NYLOCK": "NYLON INSERT LOCK NUT", "HDG": "HOT-DIP GALVANIZED",
    "GALV": "GALVANIZED", "HI-VIS": "HIGH VISIBILITY", "HIVIS": "HIGH VISIBILITY", "FTG": "FITTING",
    "DEG": "DEGREE", "TISS": "TISSUE", "GLS": "GLASSES", "AF": "ANTI-FOG", "PF": "POWDER-FREE",
    "TWL": "TOWEL", "TWLS": "TOWELS", "TP": "TISSUE", "BATT": "BATTERY", "ALK": "ALKALINE",
}  # fmt: skip
UOM_SYNONYMS = {
    "EACH": "EA", "PC": "EA", "PCS": "EA", "PIECE": "EA", "BOX": "BX", "BXS": "BX", "CASE": "CS", "CA": "CS",
    "REEL": "RL", "ROLL": "RL", "SPL": "RL", "SPOOL": "RL", "PKG": "PK", "PACK": "PK", "PKT": "PK",
    "BUNDLE": "BDL", "BD": "BDL", "BNDL": "BDL", "DOZ": "DZ", "DOZEN": "DZ", "REAM": "RM", "FEET": "FT",
    "PR": "PR", "PAIR": "PR", "BAG": "BG", "CT": "CT", "CTN": "CS", "M": "M", "MFT": "M",
}  # fmt: skip


def normalise(text: str) -> str:
    t = text.upper().replace("''", '"')
    t = re.sub(r'"\s*(?=-)', "", t)  # 1/2"-13 -> 1/2-13
    t = re.sub(r'"\s*(?=X)', " ", t)  # 4.5" X 7/8 -> 4.5 X 7/8  # 1/2"-13 -> 1/2-13 ; 4.5" X 7/8 -> 4.5 X 7/8
    t = t.replace('"', " IN ").replace("#", " NO ")
    t = re.sub(r"(\d)\s*X\s*(\d)", r"\1 X \2", t)  # 8.5X11 -> 8.5 X 11
    t = re.sub(r"(\d)([A-Z])", r"\1 \2", t)  # 20LB -> 20 LB, 60G -> 60 G
    t = re.sub(r"([A-Z])(\d)", r"\1 \2", t)
    t = re.sub(r"[,()/](?!\d)|(?<!\d)/", " ", t)
    words = t.split()
    out = []
    i = 0
    while i < len(words):
        pair = " ".join(words[i : i + 2])
        if pair in ABBREV:
            out.append(ABBREV[pair])
            i += 2
            continue
        out.append(ABBREV.get(words[i], words[i]))
        i += 1
    return " ".join(out)


def tokens(text: str) -> list[str]:
    return re.findall(r"\d+(?:[./-]\d+)*(?:-\d+/\d+)?|[A-Z]+", normalise(text))


ATTR_PATTERNS = [
    (r"\b(\d+/\d+|\d+)-(\d+)\b", "thread"),  # 1/2-13
    (r"\b(\d+)\s*AWG\b", "awg"),
    (r"\b(\d+(?:\.\d+)?)\s*MIL\b", "mil"),
    (r"\b(\d+)\s*(?:G|GRIT)\b", "grit"),
    (r"\b(\d+)\s*LB\b", "lb"),
    (r"\b(\d+)\s*GAL\b", "gal"),
    (r"\b(\d+)\s*BRIGHT\b", "bright"),
    (r"\bGRADE\s*(\d+)\b", "grade"),
    (r"\bSCHEDULE\s*(\d+)\b", "schedule"),
    (r"\bTYPE\s*(\d+)\b", "type"),
    (r"\b(\d+)\s*ML\b", "ml"),
    (r"\b(\d+)\s*ECT\b", "ect"),
]


NUMBER = r"\d+-\d+/\d+|\d+/\d+|\d+\.\d+|\d+"


def attributes(text: str) -> set[tuple[str, str]]:
    t = normalise(text)
    out = {(name, m.group(1)) for pat, name in ATTR_PATTERNS[1:] for m in re.finditer(pat, t)}
    for m in re.finditer(r"\b(\d+/\d+|\d+)\s*-\s*(\d+)\b(?!/)", t):  # thread 1/2-13: diameter + pitch
        out |= {("dim", _dim(m.group(1))), ("pitch", m.group(2))}
    # Dimensions: fractions and decimals anywhere; whole numbers only next to X, IN or FT.
    for m in re.finditer(rf"(?<![\d/.-])({NUMBER})(?![\d/.-])", t):
        v, before, after = m.group(1), t[: m.start()].rstrip(), t[m.end() :].lstrip()
        if any(("pitch", v) == a for a in out) or before.endswith(("GRADE", "SCHEDULE", "TYPE", "NO", "NRR")):
            continue
        if re.fullmatch(r"\d+", v) and not (before.endswith(" X") or after.startswith(("X ", "IN", "FT"))):
            continue
        if re.match(r"(AWG|MIL|G\b|GRIT|LB|GAL|BRIGHT|ML|ECT)", after):
            continue
        out.add(("dim", _dim(v)))
    return out


def _dim(s: str) -> str:
    """'1-1/2' -> '1.5', '4-1/2' -> '4.5', '3/8' -> '0.375', '4.5' -> '4.5'."""
    m = re.fullmatch(r"(\d+)-(\d+)/(\d+)", s)
    if m:
        return f"{int(m.group(1)) + int(m.group(2)) / int(m.group(3)):g}"
    m = re.fullmatch(r"(\d+)/(\d+)", s)
    if m:
        return f"{int(m.group(1)) / int(m.group(2)):g}"
    return f"{float(s):g}"


@dataclass
class Catalogue:
    skus: list[str]
    text: dict[str, str]
    uoms: dict[str, dict[str, int]]

    @classmethod
    def load(cls, erp_dir: Path = Path("data/generated/erp")) -> Catalogue:
        rows = list(csv.DictReader((erp_dir / "catalogue.csv").open(encoding="utf-8")))
        uoms: dict[str, dict[str, int]] = {}
        for r in csv.DictReader((erp_dir / "catalogue_uoms.csv").open(encoding="utf-8")):
            uoms.setdefault(r["sku_id"], {})[r["uom"]] = int(r["base_qty"])
        return cls([r["sku_id"] for r in rows], {r["sku_id"]: r["description"] for r in rows}, uoms)


class BM25:
    def __init__(self, docs: dict[str, str], k1: float = 1.2, b: float = 0.75):
        self.ids = list(docs)
        self.tf = [Counter(tokens(docs[i])) for i in self.ids]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.len) / len(self.len)
        df = Counter(t for c in self.tf for t in c)
        n = len(self.ids)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query: str) -> dict[str, float]:
        q = tokens(query)
        out = {}
        for i, (tf, ln) in enumerate(zip(self.tf, self.len, strict=True)):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * ln / self.avg))
            out[self.ids[i]] = s
        return out


def attribute_agreement(query: str, candidate: str) -> tuple[int, int]:
    """(attributes the query states that the candidate contradicts, attributes that agree)."""
    qa, ca = attributes(query), attributes(candidate)
    ca_names = {n for n, _ in ca}
    conflicts = sum(1 for a in qa if a not in ca and (a[0] in ca_names or a[0] == "dim"))
    return conflicts, len(qa & ca)


def resolve_uom(billed_uom: str, text: str, sku_uoms: dict[str, int]) -> int | None:
    """Base units per billed unit. An explicit count (BX50, C/100, '50/BX', '(25 PC)') overrides the
    catalogue's standard pack; otherwise the catalogue's quantity for the normalised unit code."""
    u = billed_uom.upper().strip()
    m = re.fullmatch(r"([A-Z]+)(\d+)", u) or re.fullmatch(r"([A-Z]+)/(\d+)", u)
    if m:
        return int(m.group(2))
    if u == "C":  # hundred
        return 100
    code = UOM_SYNONYMS.get(u, u)
    t = text.upper()
    m = re.search(r"\b(\d+)\s*/\s*(?:BX|BOX|PK|CS|BG|CT)\b|\((\d+)\s*(?:PC|PCS|CT|EA)?\)|\b(\d+)\s*(?:PC|PCS)\b", t)
    if m and code in ("BX", "PK", "CS", "BG", "CT"):
        return int(next(g for g in m.groups() if g))
    if code == "EA":
        return 1
    if code == "M" and "FT" in sku_uoms:
        return 1000
    return sku_uoms.get(code)


def build_pairs(gen_dir: Path = Path("data/generated"), split: str = "cal") -> list[dict]:
    """Distinct (vendor text, billed unit, SKU) triples from generated invoices of one vendor split.
    The SKU comes from the ERP's vendor-part table, not from the quarantined labels."""
    import json

    part_sku = {
        r["vendor_part"]: (r["vendor_id"], r["sku_id"])
        for r in csv.DictReader((gen_dir / "erp" / "vendor_items.csv").open(encoding="utf-8"))
    }
    split_of = {}
    for r in csv.DictReader((gen_dir / "meta" / "doc_index.csv").open(encoding="utf-8")):
        split_of[r["doc_id"]] = r["split"]
    seen, out = set(), []
    with (gen_dir / "documents" / "invoices.jsonl").open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if split_of[d["doc_id"]] != split:
                continue
            for ln in d["lines"]:
                hit = part_sku.get(ln["vendor_part"])
                key = (ln["description"], ln["uom"])
                if hit and key not in seen:
                    seen.add(key)
                    out.append({"text": ln["description"], "uom": ln["uom"], "sku": hit[1], "vendor_id": hit[0]})
    return out


# ---------------------------------------------------------------------------------------------
# Reranker: conditional logit over BM25 candidates, then a calibrated confidence for abstaining.

N_CAND = 20
FEATURES = ["bm25_rel", "bm25_rank", "conflicts", "agree", "jaccard", "char_sim", "dense"]


def _features(query: str, cands: list[str], bm: dict[str, float], cat: Catalogue, dense: dict | None):
    from difflib import SequenceMatcher

    import numpy as np

    top = max(bm[c] for c in cands) or 1.0
    qn = normalise(query)
    qt = set(tokens(query))
    rows = []
    for r, c in enumerate(cands):
        conf, agree = attribute_agreement(query, cat.text[c])
        ct = set(tokens(cat.text[c]))
        rows.append(
            [
                bm[c] / top,
                1 / (r + 1),
                conf,
                agree,
                len(qt & ct) / max(1, len(qt | ct)),
                SequenceMatcher(None, qn, normalise(cat.text[c])).ratio(),
                dense[c] if dense else 0.0,
            ]
        )
    return np.array(rows, dtype=float)


class Matcher:
    def __init__(self, cat: Catalogue, embedder=None):
        self.cat, self.bm25, self.embedder = cat, BM25(cat.text), embedder
        self.w = None
        self.platt = (1.0, 0.0, 0.0)

    def candidates(self, query: str, exclude: str | None = None):
        s = self.bm25.scores(query)
        dense = self.embedder.similarities(query) if self.embedder else None
        pool = sorted((k for k in s if k != exclude), key=s.get, reverse=True)[:N_CAND]
        if dense:  # add the best dense hits that BM25 missed
            extra = [k for k in sorted(dense, key=dense.get, reverse=True)[:5] if k not in pool and k != exclude]
            pool += extra
        return pool, _features(query, pool, s, self.cat, dense)

    def fit(self, pairs: list[dict], epochs: int = 300, lr: float = 0.5, l2: float = 1e-3):
        import numpy as np

        data = []
        for p in pairs:
            cands, X = self.candidates(p["text"])
            if p["sku"] in cands:
                data.append((X, cands.index(p["sku"])))
        mu = np.concatenate([X for X, _ in data]).mean(0)
        sd = np.concatenate([X for X, _ in data]).std(0) + 1e-6
        self.mu, self.sd = mu, sd
        w = np.zeros(len(FEATURES))
        for _ in range(epochs):
            g = np.zeros_like(w)
            for X, y in data:
                Z = (X - mu) / sd
                s = Z @ w
                p = np.exp(s - s.max())
                p /= p.sum()
                g += Z.T @ p - Z[y]
            w -= lr * (g / len(data) + l2 * w)
        self.w = w
        return self

    def score(self, query: str, exclude: str | None = None):
        import numpy as np

        cands, X = self.candidates(query, exclude)
        s = ((X - self.mu) / self.sd) @ self.w
        p = np.exp(s - s.max())
        p /= p.sum()
        i = int(p.argmax())
        # Raw evidence for "the top answer is right": its softmax probability and its attribute conflicts.
        return cands[i], float(p[i]), float(X[i, FEATURES.index("conflicts")])

    def calibrate(self, pairs: list[dict], holdout_share: float = 0.2, seed: int = 0):
        """Platt scaling on (log-odds of top probability, conflicts). Some calibration lines have their
        correct SKU removed from the catalogue, so the matcher learns what a near miss looks like."""
        import numpy as np

        rng = np.random.default_rng(seed)
        X, y = [], []
        for p in pairs:
            hide = rng.random() < holdout_share
            sku, prob, conf = self.score(p["text"], exclude=p["sku"] if hide else None)
            X.append([math.log(prob / max(1e-6, 1 - prob)), conf])
            y.append(0.0 if hide else float(sku == p["sku"]))
        X, y = np.array(X), np.array(y)
        A = np.c_[X, np.ones(len(X))]
        w = np.zeros(3)
        for _ in range(2000):
            q = 1 / (1 + np.exp(-(A @ w)))
            w -= 0.1 * (A.T @ (q - y) / len(y) + 1e-4 * w)
        self.platt = w
        return self

    def predict(self, text: str, billed_uom: str, vendor_parts: dict[str, str] | None = None):
        """vendor_parts: the vendor's part-number -> SKU table from the ERP. A printed part number
        that is in it decides the SKU outright; otherwise the text matcher runs."""
        if vendor_parts:
            for tok in re.findall(r"[A-Z0-9]+-[A-Z0-9]+", text.upper()):
                if tok in vendor_parts:
                    sku = vendor_parts[tok]
                    return sku, 0.999, resolve_uom(billed_uom, text, self.cat.uoms.get(sku, {}))
        sku, prob, conf = self.score(text)
        z = self.platt[0] * math.log(prob / max(1e-6, 1 - prob)) + self.platt[1] * conf + self.platt[2]
        confidence = 1 / (1 + math.exp(-z))
        return sku, confidence, resolve_uom(billed_uom, text, self.cat.uoms.get(sku, {}))


class Embedder:
    """bge-small-en-v1.5 (MIT): CLS pooling, unit-normalised; queries get bge's retrieval prefix.
    Catalogue embeddings are computed once. Loads from the local Hugging Face cache."""

    PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, cat: Catalogue, model: str = "BAAI/bge-small-en-v1.5", local_only: bool = True):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model, local_files_only=local_only)
        self.model = AutoModel.from_pretrained(model, local_files_only=local_only).eval()
        self.ids = cat.skus
        self.C = self.encode([cat.text[s] for s in self.ids])
        self._cache: dict[str, dict[str, float]] = {}

    def encode(self, texts: list[str], prefix: str = ""):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), 64):
                b = self.tok([prefix + t for t in texts[i : i + 64]], padding=True, truncation=True,
                             max_length=64, return_tensors="pt")  # fmt: skip
                v = self.model(**b).last_hidden_state[:, 0]
                out.append(self.torch.nn.functional.normalize(v, dim=-1))
        return self.torch.cat(out)

    def similarities(self, query: str) -> dict[str, float]:
        if query not in self._cache:
            q = self.encode([query], self.PREFIX)
            sims = (q @ self.C.T)[0].tolist()
            self._cache[query] = dict(zip(self.ids, sims, strict=True))
        return self._cache[query]
