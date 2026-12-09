# Training LayoutLMv3 on Kaggle

The full run takes about 15 hours on a laptop CPU (measured: 0.21 pages/s). On a Kaggle T4 it should take well under an hour.

1. **Build the upload:** `uv run python training/package_kaggle.py`. This writes `artifacts/kaggle/apmatch-layout.zip` (about 21 MB): `layout/*.jsonl`, page images at 224×224, and the training script.
2. **Create the dataset:** on kaggle.com, go to Datasets → New Dataset. Upload the zip, name it `apmatch-layout`, and keep it **Private**.
3. **Create the notebook:** go to Code → New Notebook → Add Input, and pick `apmatch-layout`. Under Settings, set Accelerator to **GPU T4 x2** (or P100) and turn **Internet on** (needed to download the base model).
4. **Run** one cell:
   ```
   !pip install -q "transformers==5.27.0" accelerate
   !python /kaggle/input/apmatch-layout/apmatch-layout/train_layoutlmv3.py --data /kaggle/input/apmatch-layout/apmatch-layout --out /kaggle/working --epochs 8
   ```
   If Kaggle unpacks the zip one level higher, drop one `apmatch-layout/` from both paths.
5. **Download the results:** from the notebook's Output panel, download `preds_test.jsonl`, `preds_val.jsonl` and `train_log.json` into `artifacts/layoutlmv3/`.
6. **Score locally** with the same decoder as the baseline and the ceiling:
   ```
   uv run python -m apmatch.evaluation.score_token_preds artifacts/layoutlmv3/preds_test.jsonl test
   ```

The seed is fixed (20261208). The checkpoint stays on Kaggle and isn't needed for scoring.
