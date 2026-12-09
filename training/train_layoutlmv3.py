"""Fine-tune LayoutLMv3-base to label OCR words with invoice fields. Runs on a Kaggle or Colab GPU.

Inputs (upload as one Kaggle dataset):
    layout/train.jsonl, layout/val.jsonl, layout/test.jsonl   from apmatch.tokens.export
    images/train/*.jpg, images/val/*.jpg, images/test/*.jpg    from data/rendered/<split>/
Output:
    preds_test.jsonl: per page, the predicted label id for every word. Score it locally with
    `uv run python -m apmatch.evaluation.score_token_preds preds_test.jsonl`.

Licence note: the microsoft/layoutlmv3-base weights are CC BY-NC-SA 4.0 (non-commercial). Swap
MODEL for "SCUT-DLVCLab/lilt-roberta-en-base" (MIT) for a permissive comparison; LiLT takes no image.

    pip install -q "transformers==5.27.0" accelerate
    python train_layoutlmv3.py --data /kaggle/input/apmatch-layout --out /kaggle/working
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    AutoProcessor,
    LayoutLMv3ForTokenClassification,
    Trainer,
    TrainingArguments,
)

MODEL = "microsoft/layoutlmv3-base"
LABELS = [
    "O",
    "vendor_name",
    "vendor_address",
    "invoice_number",
    "invoice_date",
    "due_date",
    "terms",
    "po_ref",
    "bill_to",
    "line_part",
    "line_description",
    "line_qty",
    "line_uom",
    "line_unit_price",
    "line_amount",
    "subtotal",
    "charge_label",
    "charge_amount",
    "tax",
    "total",
    "remit_bank",
    "remit_routing",
    "remit_account",
    "notes",
    "hidden_text",
]  # fmt: skip  (must match apmatch.tokens.LABELS)
SEED = 20261208


class Pages(Dataset):
    def __init__(self, path: Path, img_dir: Path, processor):
        self.rows = [json.loads(x) for x in path.open(encoding="utf-8")]
        self.img_dir, self.p = img_dir, processor

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(self.img_dir / r["image"]).convert("RGB")
        enc = self.p(
            img, r["words"], boxes=r["boxes"], word_labels=r["labels"],
            truncation=True, max_length=512, padding="max_length", return_tensors="pt",
        )  # fmt: skip
        return {k: v.squeeze(0) for k, v in enc.items()}


def word_predictions(model, processor, rows, img_dir, device) -> list[list[int]]:
    """Label of each word = prediction on its first sub-token. Pages longer than 512 tokens are read in
    successive windows, each starting at the first word the previous window did not reach."""
    model.eval()
    out = []
    for r in rows:
        img = Image.open(img_dir / r["image"]).convert("RGB")
        labs = [0] * len(r["words"])
        start = 0
        while start < len(r["words"]):
            enc = processor(
                img, r["words"][start:], boxes=r["boxes"][start:], truncation=True, max_length=512, return_tensors="pt"
            )
            word_ids = enc.word_ids(0)
            with torch.no_grad():
                pred = model(**{k: v.to(device) for k, v in enc.items()}).logits[0].argmax(-1).tolist()
            seen = set()
            for tok, w in enumerate(word_ids):
                if w is not None and w not in seen:
                    seen.add(w)
                    labs[start + w] = pred[tok]
            reached = max(seen) + 1 if seen else len(r["words"]) - start
            start += max(1, reached)
        out.append(labs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=float, default=8)
    args = ap.parse_args()
    random.seed(SEED), np.random.seed(SEED), torch.manual_seed(SEED)

    processor = AutoProcessor.from_pretrained(MODEL, apply_ocr=False)
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        MODEL, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id={x: i for i, x in enumerate(LABELS)}
    )
    train = Pages(args.data / "layout/train.jsonl", args.data / "images/train", processor)
    val = Pages(args.data / "layout/val.jsonl", args.data / "images/val", processor)

    targs = TrainingArguments(
        output_dir=str(args.out / "ckpt"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        learning_rate=3e-5,
        warmup_steps=0.1,  # transformers 5: a value below 1 is a fraction of total steps
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        fp16=torch.cuda.is_available(),
        logging_steps=25,
        seed=SEED,
        report_to=[],
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train, eval_dataset=val)
    trainer.train()
    (args.out / "train_log.json").write_text(json.dumps(trainer.state.log_history, indent=1))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    for split in ("val", "test"):
        rows = [json.loads(x) for x in (args.data / f"layout/{split}.jsonl").open(encoding="utf-8")]
        preds = word_predictions(trainer.model.to(device), processor, rows, args.data / f"images/{split}", device)
        with (args.out / f"preds_{split}.jsonl").open("w", encoding="utf-8") as f:
            for r, p in zip(rows, preds, strict=True):
                f.write(json.dumps({"doc_id": r["doc_id"], "page": r["page"], "image": r["image"], "labels": p}) + "\n")


if __name__ == "__main__":
    main()
