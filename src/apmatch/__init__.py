"""AP three-way match and exception triage."""

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(prog="apmatch")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="write the synthetic ERP world, invoices and labels")
    g.add_argument("--out", type=Path, default=Path("data/generated"))
    g.add_argument("--scale", type=float, default=1.0)
    sub.add_parser("load", help="load the ERP tables into Postgres")
    r = sub.add_parser("render", help="render a sample of invoices to images with labelled word boxes")
    r.add_argument("--per-template", type=int, default=5)
    r.add_argument("--out", type=Path, default=Path("data/rendered/sample"))
    sub.add_parser("build-extraction-sets", help="render the train/val/test extraction sets")
    args = ap.parse_args()
    if args.cmd == "generate":
        from apmatch.generate import generate

        print(json.dumps(generate(args.out, scale=args.scale), indent=2))
    elif args.cmd == "load":
        from apmatch.load import load_erp

        print(json.dumps(load_erp(), indent=2))
    elif args.cmd == "render":
        from apmatch.render import sample_and_render

        print(sample_and_render(Path("data/generated"), args.out, args.per_template), "pages")
    elif args.cmd == "build-extraction-sets":
        from apmatch.datasets import build

        print(json.dumps(build(), indent=2))
