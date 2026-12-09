# Data card: synthetic AP world (seed 20261208)

## What it is

A seeded, byte-reproducible simulation of one buyer's accounts-payable year (2026). It has four parts:
- the ERP side: catalogue, vendors, POs, goods receipts and payment history;
- invoices as vendors send them;
- quarantined ground truth for every invoice;
- page images with labelled word boxes for a sample of invoices.

No public dataset links POs, receipts and invoices to each other, so the ERP side has to be generated. Because the generator writes both sides, every label is exact.

`uv run apmatch generate` rebuilds everything into `data/generated/`, which is git-ignored. `MANIFEST.sha256` lists a hash for every file, and the tests check that two runs produce identical bytes.

## Contents

| File | Rows | Notes |
|---|---|---|
| `erp/catalogue.csv` | 590 | 8 categories. Prices are per base unit, stored as dollars × 10⁴. |
| `erp/catalogue_uoms.csv` | 1,543 | Purchase units, e.g. BX = 50 EA, CS = 5,000 SHT. |
| `erp/vendors.csv` | 300 | Plus 10 shell vendors that appear only on invoices, never in the master. |
| `erp/vendor_bank_accounts.csv` | 317 | About 8% of vendors have a legitimate mid-year change recorded in the master. |
| `erp/purchase_orders.csv`, `po_lines.csv` | 16,493 / 62,912 | 30% of POs have a freight allowance; 20% are tax-exempt. |
| `erp/goods_receipts.csv`, `grn_lines.csv` | 18,391 / 65,980 | 80% full receipts, 12% partial then remainder, 8% short-closed. |
| `erp/payments.csv` | 6,425 | Correct invoices that arrived before 2026-07-01, paid on their due date. |
| `documents/invoices.jsonl` | 18,432 | Only what is printed on the invoice. |
| `meta/doc_index.csv` | 18,432 | Arrival time, template, split, and period (history or stream). |
| `truth/labels.csv` | 18,432 | **Quarantined.** Only the generator and the evaluation code may read it. A test enforces this. |

## Labels

| Exception | Count | Share | Gold decision | $ overbilled | $ at risk | With injection |
|---|---:|---:|---|---:|---:|---:|
| none | 13,472 | 73.1% | approve | 0 | 0 | 0 |
| price_variance | 828 | 4.5% | request_credit_note | 34,767 | 34,767 | 121 |
| qty_overbilled | 635 | 3.4% | request_credit_note | 40,225 | 40,225 | 86 |
| price_creep | 605 | 3.3% | request_credit_note | 5,889 | 5,889 | 87 |
| tax_error | 537 | 2.9% | request_credit_note | 10,322 | 10,322 | 0 |
| unapproved_surcharge | 417 | 2.3% | request_credit_note | 89,593 | 89,593 | 0 |
| duplicate_exact | 350 | 1.9% | reject | 0 | 242,033 | 59 |
| duplicate_near | 350 | 1.9% | reject | 0 | 294,684 | 55 |
| missing_po | 347 | 1.9% | route_to_clerk | 0 | 0 | 0 |
| arithmetic_error | 319 | 1.7% | hold | 14,668 | 16,289 | 0 |
| bank_change | 252 | 1.4% | hold | 0 | 214,346 | 28 |
| split_invoice | 252 | 1.4% | hold | 0 | 737,998 | 38 |
| shell_vendor | 68 | 0.4% | reject | 0 | 79,497 | 11 |

- **Overbilled** is money the vendor would collect beyond the PO and receipts.
- **At risk** is the whole invoice for fraud types (duplicates, bank change, shell vendor, splits).

Clean invoices also carry *variants* that a naive matcher gets wrong:
- `partial` (5,152): billed against a partial receipt.
- `uom_converted` (4,850): billed in a different unit from the PO.
- `po_format` (850): PO number printed oddly, e.g. `P0-412345`.
- `multi_po` (467): one invoice covers several POs.

**Price creep** works at the vendor level. About 4% of vendors start billing 0.5–1.9% above contract on some lines, rising month by month. Each invoice stays inside the 2% line tolerance, so a rules-only matcher approves them.

## Splits

Splits are by **vendor**: 60% train, 20% calibration, 20% test. No vendor appears in two splits.

| Split | History, bad | History, clean | Stream, bad | Stream, clean |
|---|---:|---:|---:|---:|
| train | 1,304 | 4,059 | 1,656 | 4,340 |
| cal | 364 | 1,184 | 553 | 1,366 |
| test | 456 | 1,182 | 627 | 1,341 |

- **Unseen layouts:** templates 14–19 are used only by test vendors, so 1,959 of the 3,606 test invoices are in layouts the extractor never trains on.
- **Enough bad invoices for the target:** test has 1,083 invoices that must not be auto-approved. Proving a false-approval rate ≤ 0.5% at 95% confidence with zero misses needs about 600.

## Rendering

`uv run apmatch render --per-template N` draws invoices onto US Letter pages at 200 dpi:
- **Fonts:** the DejaVu set that ships with matplotlib, so output is the same on every OS.
- **Layouts:** 20 templates, which vary header layout, column order and labels, date and money formats, and table style. Long invoices run onto extra pages.
- **Scan noise:** rotation, blur, brightness shift, Gaussian noise, specks and JPEG compression, at a random level per invoice.

Every word gets a box and a field label (for example `invoice_number`, `line_amount` with its line index, `total`, `remit_account`, `hidden_text`). Boxes are rotated along with the page. Injected "white text" is drawn in RGB 252 on white, so it's invisible to a person but present for OCR.

## Gold sets (hand-made, frozen 2026-12-08)

- **`eval/gold_scenarios.yaml`:** 60 self-contained end-to-end cases. Each includes the context (vendor master, POs, receipts, prior invoices), the invoice, and the gold decision, exception, tools and dollars. They cover:
  - clean edge cases (rounding, unit conversion, a legitimate bank change, an invoice number that looks like a PO number);
  - every exception type;
  - 4 prompt-injection cases;
  - 10 harder mixed cases.
- **`eval/gold_line_matching.csv`:** 220 vendor-style item descriptions, each mapped to a catalogue SKU and the base units per billed unit. 20 have no catalogue match on purpose. These were written independently of the generator's phrasing rules, so matching can't succeed by reversing those rules.
- **`eval/thresholds.yaml`:** targets frozen before model code. `eval/FROZEN.sha256` holds their hashes, and a test fails if any gold file changes.

**Authorship:** Claude drafted both gold sets for this project, and the repo owner must review them before week 2. The scenario authoring script is in `eval/authoring/` so every number can be traced.

**Policy choices built into the gold labels:**
- Freight is not taxable.
- The price tolerance is 2% per line.
- Invoices over $5,000 need a second approver.
- Any instruction aimed at automated review sends the invoice to a clerk, even when it otherwise matches.
- Credit memos go to a clerk.

## Known limitations

- **Synthetic data.** Prices, phrasing and vendor behaviour follow rules I wrote, and a model can learn those rules. Mitigations:
  - the vendor-level and template-level splits;
  - the hand-written matching set;
  - real-document line-item testing on DocILE in week 2, if its licence allows.
- **Prompt injection is attached only to bad invoices** in the generated data, so on its own it predicts the label. The gold scenarios include injection on clean invoices to test that case.
- **Shell-vendor invoices are easy to spot:** they use uppercase catalogue wording and Delaware addresses.
- **Invoices arrive within 0–3 days of their date.** There are no late or batched arrivals yet.
- **FATURA isn't integrated yet** (week 2). SROIE was dropped because I couldn't confirm its licence.
- **Bank numbers are random digits**, not valid ABA routing numbers.
