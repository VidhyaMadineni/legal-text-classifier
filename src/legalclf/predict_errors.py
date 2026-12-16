"""Score a saved fine-tuned model on the validation and test splits; write one row per passage.

    python -m legalclf.predict_errors --model-dir models/<slug> --max-len 1536
Output: results/<slug>_<split>_predictions.csv with the true and predicted label, every class probability (p_<label>),
the cited case and the start of the passage. Used for reading mistakes by hand and by legalclf.ensemble.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from . import config
from .baselines import labels_by_frequency
from .data import load_with_splits
from .finetune import make_loader, predict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--with-title", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--window", choices=["head", "citation"], default="head")
    ap.add_argument("--window-chars", type=int, default=2000)
    args = ap.parse_args()

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = load_with_splits()
    labels = labels_by_frequency(df)
    model_dir = Path(args.model_dir)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, use_kernels=False).to(device)
    assert [model.config.id2label[i] for i in range(len(labels))] == labels, "label order differs from training"

    for split in ("val", "test"):
        part = df[df["split"] == split].reset_index(drop=True)
        y = part["label"].map({lab: i for i, lab in enumerate(labels)}).to_numpy()
        preds, probs = predict(model, make_loader(tok, part, y, args, shuffle=False), device)
        out = pd.DataFrame({"case_id": part["case_id"], "true": part["label"], "pred": [labels[i] for i in preds],
                            "confidence": probs.max(1).round(4)})
        for i, lab in enumerate(labels):
            out[f"p_{lab}"] = probs[:, i].round(4)
        out["title"] = part["title"]
        out["chars"] = part["text"].str.len()
        out["text_start"] = part["text"].str.slice(0, 400).str.replace(r"\s+", " ", regex=True)
        path = config.RESULTS_DIR / f"{model_dir.name}_{split}_predictions.csv"
        out.to_csv(path, index=False)
        wrong = out[out["true"] != out["pred"]]
        print(f"{split}: {len(wrong)} of {len(out)} wrong -> {path}")
        if split == "test":
            print(wrong.groupby(["true", "pred"]).size().sort_values(ascending=False).head(10).to_string())


if __name__ == "__main__":
    main()
