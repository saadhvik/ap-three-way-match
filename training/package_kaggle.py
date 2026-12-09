"""Build the folder to upload as a private Kaggle dataset: layout/*.jsonl and page images resized to
224x224 (LayoutLMv3's input size; its processor resizes to this anyway, so nothing is lost).

    uv run python training/package_kaggle.py   ->  artifacts/kaggle/apmatch-layout/ and .zip
"""

import shutil
from pathlib import Path

from PIL import Image

src, out = Path("data"), Path("artifacts/kaggle/apmatch-layout")
if out.exists():
    shutil.rmtree(out)
(out / "layout").mkdir(parents=True)
for split in ("train", "val", "test"):
    shutil.copy(src / "layout" / f"{split}.jsonl", out / "layout" / f"{split}.jsonl")
    d = out / "images" / split
    d.mkdir(parents=True)
    for p in sorted((src / "rendered" / split).glob("*.jpg")):
        Image.open(p).convert("RGB").resize((224, 224), Image.BILINEAR).save(d / p.name, quality=92)
shutil.copy("training/train_layoutlmv3.py", out / "train_layoutlmv3.py")
shutil.make_archive(str(out), "zip", out.parent, out.name)
print(out, sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6, "MB")
