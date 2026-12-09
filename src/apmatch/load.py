"""Load the generated ERP CSVs into Postgres (schema erp). Labels are never loaded."""

from __future__ import annotations

import os
from pathlib import Path

import psycopg

DSN = os.environ.get("APM_PG_DSN", "postgresql://apmatch:apmatch_local_only@127.0.0.1:5433/apmatch")
ORDER = [
    "sites",
    "catalogue",
    "catalogue_uoms",
    "vendors",
    "vendor_items",
    "vendor_bank_accounts",
    "purchase_orders",
    "po_lines",
    "goods_receipts",
    "grn_lines",
    "payments",
]


def load_erp(gen_dir: Path = Path("data/generated"), dsn: str = DSN) -> dict[str, int]:
    counts = {}
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute("TRUNCATE " + ", ".join(f"erp.{t}" for t in ORDER) + " CASCADE")
        for table in ORDER:
            path = gen_dir / "erp" / f"{table}.csv"
            header = path.open(encoding="utf-8").readline().strip()
            # tax_exempt is written as 0/1; empty strings become NULL (open-ended bank accounts).
            with cur.copy(f"COPY erp.{table} ({header}) FROM STDIN WITH (FORMAT csv, HEADER true, NULL '')") as cp:
                cp.write(path.read_bytes())
            cur.execute(f"SELECT count(*) FROM erp.{table}")
            counts[table] = cur.fetchone()[0]
    return counts
