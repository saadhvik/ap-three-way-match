"""Fine-tune bge-small-en-v1.5 as a bi-encoder: vendor line text -> catalogue description.

Training pairs come from train-split vendors only (apmatch.linematch.build_pairs). Loss: in-batch
softmax (InfoNCE) with temperature 0.05, plus one hard negative per pair (the BM25 top hit that is
not the right SKU). CPU is enough: bge-small has 33M parameters.

    uv run python training/finetune_bge.py   ->  artifacts/models/bge-small-apmatch/
"""

from __future__ import annotations

import random
import time
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from apmatch.linematch import BM25, Catalogue, Embedder, build_pairs

SEED, OUT = 20261208, Path("artifacts/models/bge-small-apmatch")


def main(epochs: int = 2, batch: int = 32, lr: float = 3e-5, temp: float = 0.05):
    random.seed(SEED)
    torch.manual_seed(SEED)
    cat = Catalogue.load()
    bm = BM25(cat.text)
    pairs = build_pairs(split="train")
    for p in pairs:
        s = bm.scores(p["text"])
        p["neg"] = next(k for k in sorted(s, key=s.get, reverse=True) if k != p["sku"])
    tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5", local_files_only=True)
    model = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5", local_files_only=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * (len(pairs) // batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / (0.1 * steps)) * (1 - i / steps))

    def enc(texts, prefix=""):
        b = tok([prefix + t for t in texts], padding=True, truncation=True, max_length=64, return_tensors="pt")
        return torch.nn.functional.normalize(model(**b).last_hidden_state[:, 0], dim=-1)

    model.train()
    t0, step = time.time(), 0
    for ep in range(epochs):
        random.shuffle(pairs)
        for i in range(0, len(pairs) - batch + 1, batch):
            b = pairs[i : i + batch]
            q = enc([p["text"] for p in b], Embedder.PREFIX)
            docs = enc([cat.text[p["sku"]] for p in b] + [cat.text[p["neg"]] for p in b])
            logits = q @ docs.T / temp
            # Same SKU can appear twice in a batch: mask those duplicates out of the negatives.
            skus = [p["sku"] for p in b] + [p["neg"] for p in b]
            mask = torch.tensor([[skus[j] == b[r]["sku"] and j != r for j in range(len(skus))] for r in range(len(b))])
            logits = logits.masked_fill(mask, -1e4)
            loss = torch.nn.functional.cross_entropy(logits, torch.arange(len(b)))
            loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step % 20 == 0:
                print(f"epoch {ep} step {step}/{steps} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT)
    tok.save_pretrained(OUT)
    print("saved", OUT)


if __name__ == "__main__":
    main()
