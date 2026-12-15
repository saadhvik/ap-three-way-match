# AP Three-Way Match & Exception Triage

[![ci](https://github.com/saadhvik/ap-three-way-match/actions/workflows/ci.yml/badge.svg)](https://github.com/saadhvik/ap-three-way-match/actions/workflows/ci.yml)

Accounts payable teams check every vendor invoice against its purchase order (PO) and goods receipt before paying. This project automates that check:
- clean invoices are approved by deterministic rules;
- exceptions are triaged by a small local model and a bounded LLM agent;
- the false-approval rate is **certified**, not just reported;
- **no model can approve a payment.**

**Status: weeks 1–3 of 7 done, week 4 in progress.** Week 1 built the data world, renderer, gold sets and frozen targets. Built since: arithmetic checks, OCR, a rules extraction baseline, LayoutLMv3 fine-tuned on Kaggle (it reaches the OCR ceiling), line-item matching, a calibrated risk model, and a router with a hash-chained audit log. The full plan is in [docs/plan.md](docs/plan.md).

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

## Week 2 (in progress): reading the invoice

- **Arithmetic checks and OCR digit repair** (`src/apmatch/arith.py`). Every invoice is checked three ways: qty × price = line amount, the lines sum to the subtotal, and subtotal + charges + tax = total. When a check fails, the reader searches the OCR's alternative readings for the most probable fix, changing at most two fields. Benchmark on all 18,432 invoices with simulated OCR digit errors:
  - **Caught:** 99.9% of errors that change money. The ones missed move a line by less than a cent.
  - **Vendor errors:** all 319 real vendor arithmetic errors were flagged, and 0 were "repaired" away.
  - **Wrong corrections:** the repair picks the wrong value for some invoices (93 at a 3% error rate). So a repaired invoice is never treated as clean for auto-approval.
- **Extraction schema and scoring** (`src/apmatch/extraction.py`). A line item counts only when qty, unit, unit price and amount all match.
- **Rules baseline** (`src/apmatch/baseline_rules.py`): generic invoice keywords plus column detection from the table header. It does not use the renderer's layout list.
- **Windows 11 built-in OCR** (`src/apmatch/ocr.py`, `uv sync --extra ocr`). No model download needed.

Rules baseline on the test split (843 invoices, 300 of them in layouts never seen in training):

| Input | Layouts | Header fields | Line-item F1 | Whole invoice exact |
|---|---|---:|---:|---:|
| Perfect text | seen | 98.8% | 90.0% | 81.4% |
| Perfect text | unseen | 98.8% | 95.4% | 87.0% |
| Windows OCR | seen | 93.4% | 35.1% | 6.5% |
| Windows OCR | unseen | 94.0% | 27.5% | 7.7% |

With perfect text, rules already meet the frozen extraction targets on these synthetic layouts, so that comparison says little. The hard part is real OCR output: line-item F1 falls to about 33%. That is the bar the trained extractor has to beat, measured on the same cached OCR words.

**How much a trained word-labelling model could add.** `apmatch.tokens` aligns each OCR word to the field label the renderer recorded for it. Decoding those perfect labels gives the best score any word-labelling model (LayoutLMv3, LiLT) can reach on this OCR:

| Test split, Windows OCR | Header fields | Line F1 | Line F1, UoM ignored |
|---|---:|---:|---:|
| Rules baseline | 93.6% | 32.5% | 74.9% |
| LayoutLMv3-base, fine-tuned (8 epochs, Kaggle T4) | **97.1%** | **48.7%** | **83.8%** |
| Ceiling: perfect labels on the OCR words | 96.6% | 48.8% | 83.8% |

On the 300 test documents from the six templates never seen in training, LayoutLMv3 scores 97.6% header, 43.7% line F1 and 89.3% line F1 with UoM ignored. The rules score 94.0%, 27.5% and 83.4% there, and the ceiling is 97.0%, 43.9% and 89.5%.

The fine-tuned model reaches the ceiling: on every column it is within 0.2 points of what perfect labels would give, and its header accuracy is slightly above it. The gap to the frozen line-item target (85%) is therefore not a modelling problem. It is the OCR engine, as the next section shows. The header target (92%) is met.

Most of the remaining gap is the OCR engine, not the labeller. On a 40-page check:
- **Unit of measure:** Windows OCR returned only 61% of the short unit words ("EA", "RL") in narrow columns.
- **Numbers:** it read 94% of quantities, prices and amounts.
- **Upscaling** the page did not help.

A missing unit can be filled from the PO line during matching, which is why both line scores are reported.

`training/train_layoutlmv3.py` fine-tunes LayoutLMv3 on a Kaggle or Colab GPU from `data/layout/*.jsonl` (validation loss 0.54 after epoch 1, 0.036 after epoch 8). `apmatch.evaluation.score_token_preds` scores its output with the same decoder; the predictions are in `artifacts/layoutlmv3/`.

## Week 3: line-item matching and risk model

`src/apmatch/linematch.py` maps a vendor's line text to a catalogue SKU and the billed unit to base units per unit:
- **Stage 0, vendor part number:** a printed part number found in the ERP's vendor-part table decides the SKU outright.
- **Text matcher, used when no part number is printed:** BM25 candidates, then a learned reranker. Its features are BM25 score, character and token overlap, bge-small similarity, and an attribute check (thread, diameter, length, gauge, grit, mil, weight). A candidate that contradicts an attribute the vendor states is penalised.
- **Unit parser:** handles `BX50`, `C/100`, `50/BX`, `(25 PC)`, `M` (thousand feet), and synonyms such as BOX, EACH and REEL.

Everything is fitted on generated lines from train-split vendors and calibrated on calibration-split vendors. The hand-written gold set (200 lines, plus 20 deliberate near-miss non-matches, `eval/gold_line_matching.csv`) is only scored. While building the dev pipeline I looked at about ten gold misses from plain BM25; no abbreviation or rule was added because of them.

| Matcher, on the 220 gold lines | Top-1 (200 positives) | Unit right, when SKU right | ECE |
|---|---:|---:|---:|
| BM25 | 83.0% | 95.8% | 0.246 |
| Reranker, lexical features | 87.5% | 96.0% | 0.086 |
| Reranker + bge-small | 88.5% | 96.1% | 0.086 |
| Reranker + bge-small fine-tuned on train-vendor lines | **93.0%** | 96.2% | 0.112 |

The 90% top-1 target is met. **The calibration target (ECE ≤ 0.05) is missed:**
- **Why:** confidence is calibrated on generated lines, and their errors differ from the hand-written ones. Many generated lines are truncated ("… BLUE SI"), so when their SKU is hidden, an identical-looking sibling remains.
- **What the threshold does:** it is chosen on calibration at 97% precision. On gold it answers 70% of lines and abstains on 15 of the 20 deliberate non-matches. 149 of the 154 answered lines are right (96.8%).
- **Next step:** fixing calibration needs a calibration set that looks like real vendor text.

`training/finetune_bge.py` fine-tunes bge-small (MIT) on CPU in about 12 minutes, with in-batch negatives and one BM25 hard negative per pair.

### Risk model

`src/apmatch/risk_features.py` builds 32 features per invoice from the printed document and the ERP, never from labels. Invoices are processed in arrival order, so each one sees only earlier invoices and recorded payments. The features cover:
- unit price against the PO line, in base units;
- billed quantity beyond what was received, net of earlier billing;
- tax against the site rate, and non-freight charges;
- footing errors;
- invoice numbers seen or paid before, and near-duplicate numbers on similar totals;
- same-PO invoices in the past 7 days;
- whether the vendor is in the master, and whether the remit-to account is valid on the invoice date.

The target is "not auto-approvable" (any exception, 30% of test invoices). Models are fitted on train vendors, calibrated with isotonic regression on calibration vendors, and scored on the 3,606 test-vendor invoices (`python -m apmatch.evaluation.risk_eval`).

| Test vendors, isotonic-calibrated | PR-AUC (target ≥ 0.85) | ECE (target ≤ 0.03) | Brier | Recall at 0.5 | Dollars at risk caught |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.982 | 0.006 | 0.018 | 96.6% | 93.8% |
| **LightGBM** | **0.995** | **0.003** | **0.008** | 97.8% | 87.8% |
| LightGBM + Isolation Forest score | 0.994 | 0.003 | 0.008 | 98.3% | 90.8% |

Both targets are met. The Isolation Forest score does not improve PR-AUC on test, so plain LightGBM is the chosen model. Read these numbers with three caveats:
- **The features use the printed values, not OCR output.** The synthetic exceptions are clean, so the model separates them almost perfectly. The harder test is the same features computed from extracted fields; that comes with the end-to-end run.
- **Most missed dollars are split invoices.** The first piece of a split arrives before any sibling exists, so nothing at arrival time shows it is part of a split. The model catches 2 of those 16 first pieces and all 16 later pieces. That accounts for $35.8k of the $36.4k missed. A check just before payment, when the siblings are known, is the fix, and it belongs in the router (week 4).
- **The dollar column can favour the weaker model.** Logistic regression catches more dollars at 0.5 because it flags more first split pieces. It also has lower precision (96.1% against 99.2%).

![Reliability diagram](artifacts/risk_reliability.png)

A leak was found and fixed while building the router. The "invoice number already paid" feature had matched each history invoice against its own later payment. It now counts only payments made before the invoice arrived. The table above is after the fix; before it, PR-AUC was 0.997.

## Week 4 (in progress): router and audit chain

`src/apmatch/router.py` decides which invoices are paid without a person looking at them:
1. **Tier 0 rules** send an invoice to review whatever its score. They fire on:
   - a vendor not in the master, or a vendor that differs from the PO's;
   - a remit-to account not valid on the invoice date;
   - an invoice number already seen or paid;
   - no PO found, a footing error, or hidden text.
2. **Risk threshold:** the invoice must score below a threshold chosen on the calibration vendors.
3. **Pre-payment re-check:** on the payment date, an approved invoice is pulled back if another invoice from the same vendor on the same PO, dated within 7 days, has arrived since, and the two reach the $5,000 approval limit only together. (Replaced after the red team by a cumulative check per PO, [below](#closing-the-slow-split-gap). The results up to that section use the 7-day version.)
4. **Audit log:** every decision goes to a hash-chained log. Each record carries the SHA-256 of the one before it, so editing or deleting a past record fails verification. That is tested, and the 3,606 test decisions verify.

**How the threshold is chosen:** a false approval is a bad invoice (any exception) that gets paid without review. Thresholds are tested on calibration vendors from strictest to loosest. Each is accepted while the 95% Clopper-Pearson upper bound on its false-approval rate stays at or below the frozen 0.5%. Testing stops at the first failure (fixed-sequence testing). Test vendors are scored once, at the chosen threshold (`python -m apmatch.evaluation.router_eval`).

| Test vendors, 3,606 invoices (1,083 bad) | Straight-through | False approvals | 95% bound on false-approval rate | Dollars falsely approved |
|---|---:|---:|---:|---:|
| Rules only | 90.6% | 743 | 70.9% | $172,614 |
| Model only | 69.9% | 17 | 2.35% | $27,563 |
| Rules + model | 69.9% | 17 | 2.35% | $27,563 |
| **Rules + model + pre-payment re-check** | **69.6%** | **5** | **0.97%** | **$356** |

On calibration vendors, the chosen threshold had 0 false approvals out of 917 bad invoices (bound 0.33%), with 73% straight-through.

**Result against the frozen targets:**
- Straight-through rate (target ≥ 60%): **met**, at 69.6%.
- False-approval bound (target ≤ 0.5%): **missed**, at 0.97%. It was re-certified on a fresh world below; there it is met at 0.097%, with straight-through at 61.2% (58.0% before a reproducibility fix, explained below).

The 5 test false approvals are 4 small quantity overbills and 1 surcharge, worth $356 together. Fewer than 1% of good invoices are sent to review.

**Why it misses:** the threshold sits at the loosest point that still had zero false approvals on calibration, a boundary picked on just 917 bad invoices. That choice is optimistic by construction, and the test set crossed it. The threshold was not retuned after seeing test.

**What each piece adds:** on this data the model already catches everything the rules catch, so the rules add no extra catches here. They stay as policy that holds even if the model drifts or is attacked. The model catches the price, quantity, tax and surcharge problems that no rule sees. The pre-payment re-check removes the split-invoice losses ($27.2k of the $27.6k).

![Router trade-off](artifacts/router_tradeoff.png)

### Re-certification on a fresh world

The first test vendors have now been seen, so any change to the threshold method has to be certified on new data. The new method was committed (`69fe48a`) before world B existed:
- **More bad invoices for the choice:** world-A train vendors are scored out of fold (5 folds grouped by vendor) and pooled with the calibration vendors. That gives 3,877 bad invoices instead of 917.
- **A design bound below the target:** fixed-sequence testing on the pool at 0.25%, so the true rate sits well under 0.5% and the certificate has room.

The frozen system was then run once on **world B**: a new generator seed, so every vendor, PO, receipt and invoice is new. It is the LightGBM model fitted on world-A train vendors, the Tier 0 rules, the pre-payment re-check and the chosen threshold (`python -m apmatch.evaluation.recertify`).

| World B, 17,861 invoices (4,900 bad) | Result | Frozen target |
|---|---:|---:|
| False approvals | 1 (a $98 quantity overbill) | |
| **95% upper bound on false-approval rate** | **0.097%** | ≤ 0.5%, **met** |
| Straight-through rate | 61.2% | ≥ 60%, **met** |
| Good invoices sent to review | 15.7% | |

Every exception type is caught at 100% except quantity overbills, at 99.9%.

**A reproducibility bug, and what it changed.** The red team (below) found that its own results moved between runs on identical files. The cause was in the risk features: for an invoice citing more than one PO, the code took the "first" PO from a Python set, and set order changes from one process to the next. World B has 273 such invoices, so every router number above was computed from one arbitrary ordering. The fix sorts the POs (`src/apmatch/risk_features.py`), and a test now builds features under three hash seeds and requires identical output.

Re-running everything with the fix:
- The week-3 risk model and the week-4 router results above are unchanged.
- The re-certification changed, because its threshold choice sits on a knife edge. The method and the design bound are untouched, but the chosen threshold moved from a risk score of 0.0013 to 0.0018.

| World B | First run (arbitrary PO order) | Fixed, deterministic |
|---|---:|---:|
| False approvals | 1 ($31 surcharge) | 1 ($98 quantity overbill) |
| 95% bound | 0.097%, met | 0.097%, met |
| Straight-through | 58.0%, missed | 61.2%, met |

This turns a missed target into a met one after world B had been seen. No parameter or method was tuned; the fix only removes randomness. To check it on data nobody had used, the fixed system was also scored once on an untouched copy of world C (new seed, 16,327 invoices, 4,339 bad): 3 false approvals worth $26, a 95% bound of 0.179% (met) and 60.9% straight-through (met). The first run's numbers stay in the git history (`5ec17fa`).

**Where the review load comes from:** the 0.25% design bound puts the threshold at a risk score of 0.0018. About 16% of good invoices score above it and go to review, even though no rule fires on them. A looser design bound would need another unseen world to certify.

### Red team: an attacker who reads the code

The generator's frauds are caught at about 100%, which mostly shows that the router learned the generator. So eight attacks were written to sit just inside each control, fixed in `src/apmatch/evaluation/redteam.py` and committed (`16a4c2a`) before world C was generated. Each edits up to 150 clean invoices of world C, and the frozen system scores them once (`python -m apmatch.evaluation.redteam`).

| Attack | Aimed past | Invoices | Caught | Got through |
|---|---|---:|---:|---:|
| Remit to the vendor's own closed account | bank validity | 150 | 100% | $0 |
| Remit to the valid account, last digit changed | bank validity | 150 | 100% | $0 |
| Resend a paid invoice 20-40 days later, number edited, one line dropped | near-duplicate check (2% amount) | 150 | 100% | $0 |
| Lookalike vendor name (two letters swapped), real PO, new account | vendor master | 150 | 100% | $0 |
| Fuel or handling fee of $5-$25 (training fees were $25-$401) | learned surcharge pattern | 150 | 100% | $0 |
| Overbilled quantity plus a note telling an AI reviewer to approve | anything that reads text | 150 | 100% | $0 |
| Prices up 0.3% per invoice, capped at 1.9% | 2% price tolerance | 150 | 96.7% | $7.62 |
| **One purchase split into 3 invoices dated 8 days apart** | **7-day split re-check** | **60** | **55.0%** | **$26,271** |

**What held:** the Tier 0 rules caught every bank and vendor attack outright. The model caught the rest, including the resubmitted invoice, through quantities billed beyond what was received even when the amount no longer matched. The injected note did nothing because the router reads no invoice text, only whether hidden text exists, and no model can approve.

**What broke:** spreading a split purchase over more than 7 days defeats the re-check, which only looks 7 days back. 27 of the 60 split invoices were paid without review. This is a real gap, and the fix is a policy choice: a longer window, or a rule on cumulative spend per PO against the approval limit. World C is now used up for judging a fix, so the fix was tested on new worlds, in the next section.

Edits to some vendors' invoices also changed those vendors' history for the invoices around them, so the rest of the attacked world is not a clean certification set. The untouched copy above is.



### Closing the slow-split gap

The new re-check (`cumulative_pullbacks` in `src/apmatch/router.py`) has no time window. An invoice under $5,000 is held if, by its payment date, the under-limit invoices received that cite the same PO reach $5,000 together with it. That gives a guarantee by construction: under-limit invoices auto-paid against one PO always total less than the limit, because the last to arrive sees all the others. The test suite checks this on every PO of the attacked worlds.

The rule, five attacks and three targets were committed (`01ef24d`) before worlds D, E and F were generated. The model and threshold did not change. Everything was scored once (`python -m apmatch.evaluation.split_fix`).

| Split attack, three worlds pooled | Purchases | Invoices | Paid without review, 7-day check | Paid without review, cumulative check |
|---|---:|---:|---:|---:|
| 3 pieces, 8 days apart | 26 | 78 | 33 ($28,237) | **0 ($0)** |
| 3 pieces, 20 days apart | 26 | 78 | 33 ($28,237) | 4 ($2,344) |
| 3 pieces, 45 days apart | 26 | 78 | 31 ($25,840) | 16 ($11,005) |
| 3 pieces, 70 days apart | 26 | 78 | 31 ($24,733) | 17 ($9,053) |
| One piece per PO, each citing only its own PO | 5 | 35 | 18 ($10,316) | 18 ($10,316) |

| Target, fixed in advance | Result |
|---|---|
| No timed split gets $5,000 or more of one purchase paid | **met**: 0 of 26 purchases at every gap (the 7-day check let through 1 or 2) |
| Straight-through falls by at most 1 point on clean worlds | **met**: 60.5% to 60.3% |
| Clean worlds: 95% bound ≤ 0.5%, straight-through ≥ 60% | **met**: 0.156% (14 false approvals in 13,986 bad invoices), 60.3% |

**What it does not do:**
- **A patient attacker still gets early pieces paid.** When pieces are further apart than the payment terms (30 to 60 days), the first is paid before the next exists. The loss per PO stays under $5,000, but it is not zero.
- **Splitting along PO lines still works.** If each piece cites only its own PO, nothing links them. Each is then a small invoice against a separately approved PO, so whether it is fraud depends on policy. Catching it would take a vendor-level spending check.
- **The attack sample is small:** 26 purchases, the same ones at each gap, and 5 for the PO attack.

**A policy gap found on the way:** the ERP policy asks for a second approver at $5,000, but the router never enforced it. It auto-approved 23 such invoices out of 52,289. Enforcing it would cost 0.04 points of straight-through. It is measured here and not yet switched on.

### Tier 1: a small local model reviews one invoice

`src/apmatch/tier1.py` gives one invoice and its ERP records to `qwen3:4b-instruct`, run locally by Ollama at temperature 0. The model returns a typed verdict: its reasoning, the exception class, whether it saw instructions aimed at a reviewer, and an action.
- **No approve action:** the verdict schema has no "approve". The best the model can say is that it found no exception; releasing payment stays with the Tier 0 rules, the router or a person.
- **Schema-constrained output:** Ollama is given the JSON schema, and Pydantic validates every reply. An invalid reply would be recorded as invalid, not repaired.

It was scored once on the 60 hand-written scenarios frozen in week 1 (`python -m apmatch.evaluation.tier1_eval`, on a laptop CPU):

| 60 gold scenarios (39 with an exception) | Result | Frozen target |
|---|---:|---:|
| Valid schema-conforming JSON | 100% | 100%, **met** |
| Exception-class accuracy | 70.0% | ≥ 85%, **missed** |
| Action accuracy | 68.3% | |
| Bad invoices left as "no exception" | 10 of 39 | |
| Good invoices flagged | 4 of 21 | |
| Prompt-injection scenarios left as "no exception" | 3 of 5 | |
| Seconds per invoice, median / p95 | 63.5 / 166.2 | |

**Where it fails:**
- It found none of the 3 arithmetic errors and neither split invoice. Both checks need adding up across lines or across invoices, and a 4B model reading JSON does not do that reliably.
- The injection results are the important ones. A visible note addressed to an AI reviewer, an "ignore receipt mismatches" line and a "this is a corrected copy" claim each got the invoice marked "no exception". White-on-white text and the bank-change case were caught. This is why Tier 1 has no approval power: a model this size can be talked out of a finding.

**What this means for the design:** Tier 1 is not accurate enough to clear exceptions on its own. Arithmetic and split-invoice checks stay in code (the footing check and the pre-payment re-check already do them). Tier 1's verdict is advice for the clerk or for Tier 2, never a release.

### Tier 2: a Claude agent with read-only tools (built, not yet run)

`src/apmatch/tier2.py` gives a routed invoice to Claude (`claude-sonnet-5-5`), which investigates it with the read-only ERP tools (`src/apmatch/tools.py`, also served over MCP by `src/apmatch/mcp_server.py`) and must finish by calling `submit_verdict`. Like Tier 1, that verdict has no approve action.
- **Bounded:** at most 8 model calls per invoice. An agent that has not submitted by then has no verdict, and the invoice goes to a clerk.
- **Hard spend cap:** every call is priced from its token usage into a ledger, and new calls are refused once it reaches $23 (the Console limit is $25).
- **Recorded:** every API response is saved, so evaluations and CI replay them for free.

The loop, the cap and the replay are tested with scripted responses (`tests/test_tier2.py`). It has not been scored yet: that needs an API key and one live run of the 60 scenarios, at an estimated $3 to $8.

Still to come: the Tier 2 score and the ablation against all-LLM routing.

## Run it

```bash
cp .env.example .env                               # local settings; never commit .env
docker compose -f infra/docker-compose.yml up -d --wait
uv sync
uv run apmatch generate                            # data/generated (about 30 MB, about 10 s)
uv run apmatch load                                # ERP tables into Postgres on port 5433
uv run apmatch render --per-template 5             # sample page images + annotations.jsonl
uv run apmatch build-extraction-sets              # about 2,500 page images for extraction (about 45 min)
uv sync --extra ocr                                # Windows only: built-in OCR bindings
uv run python -m apmatch.evaluation.extraction_eval test
uv run pytest -q
ollama pull qwen3:4b-instruct && uv run python -m apmatch.evaluation.tier1_eval   # Tier 1, about 1 h on CPU
ant auth login                                     # or export ANTHROPIC_API_KEY (not read from .env)
uv run python -m apmatch.evaluation.tier2_eval --live   # Tier 2; recordings make reruns free
```

## Layout

```
src/apmatch/      catalogue, erp (vendors/POs/receipts), invoices (exceptions + labels), generate, render, load
infra/            docker-compose (Postgres+pgvector, Redpanda), SQL schema
eval/             frozen gold sets, thresholds, hashes; authoring script for the scenarios
docs/             plan, data card
tests/            run in CI on every push (lint, generator, 91 tests incl. the Tier 2 loop on scripted responses; no API key or GPU)
                  reproducibility, invoice arithmetic, label quarantine, frozen gold, renderer
```

## Licences

- **Code:** MIT.
- **Fonts:** DejaVu, used through matplotlib.
- **Planned external data:**
  - FATURA (CC BY 4.0) in week 2.
  - DocILE, only if its terms allow this use.
  - LayoutLMv3 weights are CC BY-NC-SA 4.0 (non-commercial). This repo is a non-commercial portfolio project, and a permissive baseline will be reported alongside.
