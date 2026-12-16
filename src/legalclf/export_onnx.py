"""Export the fine-tuned transformer to ONNX and quantise it to int8, for a small CPU-only demo (no PyTorch at run time).

    python -m legalclf.export_onnx --model-dir models/<run> --check 400
Writes models/<run>/onnx/model.onnx (fp32) and model_int8.onnx (int8 weights, about 4x smaller), then checks the int8 model
against the saved fp32 test predictions (results/<run>_test_predictions.csv) on --check random test rows.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import config
from .baselines import labels_by_frequency
from .data import load_with_splits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--check", type=int, default=400)
    args = ap.parse_args()

    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_dir = Path(args.model_dir)
    out = model_dir / "onnx"
    out.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_dir)
    # eager attention: plain matrix ops that export cleanly (the fused GPU attention kernels do not)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, use_kernels=False,
                                                               attn_implementation="eager").eval()
    enc = tok("A v B", "a short passage " * 20, return_tensors="pt")
    fp32, int8 = out / "model.onnx", out / "model_int8.onnx"
    t0 = time.time()
    with torch.no_grad():
        torch.onnx.export(model, (enc["input_ids"], enc["attention_mask"]), str(fp32), dynamo=False,
                          input_names=["input_ids", "attention_mask"], output_names=["logits"], opset_version=17,
                          dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                                        "logits": {0: "batch"}})
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
    mb = {p.name: round(p.stat().st_size / 1e6) for p in (fp32, int8)}
    print(f"exported in {time.time() - t0:.0f}s, size in MB: {mb}")

    df = load_with_splits()
    labels = labels_by_frequency(df)
    te = df[df["split"] == "test"].reset_index(drop=True)
    ref = pd.read_csv(config.RESULTS_DIR / f"{model_dir.name}_test_predictions.csv")
    rows = np.random.default_rng(config.SEED).choice(len(te), args.check, replace=False)
    sess = ort.InferenceSession(str(int8), providers=["CPUExecutionProvider"])
    got, t0 = [], time.time()
    for i in rows:
        e = tok(te.at[i, "title"], te.at[i, "text"], truncation="only_second", max_length=args.max_len, return_tensors="np")
        logits = sess.run(["logits"], {"input_ids": e["input_ids"], "attention_mask": e["attention_mask"]})[0][0]
        got.append(labels[int(logits.argmax())])
    sec = (time.time() - t0) / len(rows)
    agree = np.mean(np.array(got) == ref.loc[rows, "pred"].to_numpy())
    acc_int8 = np.mean(np.array(got) == te.loc[rows, "label"].to_numpy())
    acc_fp32 = np.mean(ref.loc[rows, "pred"].to_numpy() == te.loc[rows, "label"].to_numpy())
    print(f"int8 vs fp32 on {len(rows)} test rows: same label {agree:.3f}; accuracy int8 {acc_int8:.3f} vs fp32 "
          f"{acc_fp32:.3f}; {sec:.2f} s per passage on CPU")


if __name__ == "__main__":
    main()
