# AP Three-Way Match & Exception Triage

Accounts payable teams check every vendor invoice against its purchase order (PO) and goods receipt before paying. This project automates that check:
- clean invoices are approved by deterministic rules;
- exceptions are triaged by a small local model and a bounded LLM agent;
- the false-approval rate is **certified**, not just reported;
- **no model can approve a payment.**

**Status: week 1 of 7, done.** The data world, invoice renderer, gold sets and frozen targets are built. No models yet. The full plan is in [docs/plan.md](docs/plan.md).

## Week 1

- **Synthetic ERP world**, seeded and byte-reproducible: 590 catalogue items, 300 vendors, 16.5k POs, 18.4k goods receipts and 18.4k invoices for 2026. About 27% of invoices are wrong in one of 12 ways:
  - price variance, quantity overbilled, unapproved surcharges, tax errors, arithmetic errors;
  - exact and near duplicates, vendor bank-account changes, invoices split under the $5,000 approval limit, shell vendors, missing POs;
  - slow price creep that stays inside tolerance on every single invoice.

  Labels live in a quarantined folder, and a test fails if pipeline code reads them. See the [data card](docs/data_card.md).
- **Invoice renderer:** 20 layouts with multi-page support and scan noise. Every printed word has a box and a field label, which become extraction training data in week 2.
- **Postgres + Redpanda stack:** ERP tables with foreign keys and checks, plus `invoices.raw` and `invoices.dlq` topics.
- **Gold sets and targets, frozen before any model code:**
  - 60 end-to-end scenarios with gold decisions and tools;
  - 220 vendor-wording lines to match to catalogue items;
  - targets including *false approvals ≤ 0.5% at 95% confidence* and *0 unauthorized approvals*.

  Hashes in `eval/FROZEN.sha256` are checked by the tests.

## Run it

```bash
cp .env.example .env                               # local settings; never commit .env
docker compose -f infra/docker-compose.yml up -d --wait
uv sync
uv run apmatch generate                            # data/generated (about 30 MB, about 10 s)
uv run apmatch load                                # ERP tables into Postgres on port 5433
uv run apmatch render --per-template 5             # sample page images + annotations.jsonl
uv run pytest -q
```

## Layout

```
src/apmatch/      catalogue, erp (vendors/POs/receipts), invoices (exceptions + labels), generate, render, load
infra/            docker-compose (Postgres+pgvector, Redpanda), SQL schema
eval/             frozen gold sets, thresholds, hashes; authoring script for the scenarios
docs/             plan, data card
tests/            reproducibility, invoice arithmetic, label quarantine, frozen gold, renderer
```

## Licences

- **Code:** MIT.
- **Fonts:** DejaVu, used through matplotlib.
- **Planned external data:**
  - FATURA (CC BY 4.0) in week 2.
  - DocILE, only if its terms allow this use.
  - LayoutLMv3 weights are CC BY-NC-SA 4.0 (non-commercial). This repo is a non-commercial portfolio project, and a permissive baseline will be reported alongside.
