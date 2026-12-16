"""The demo's model: 0.3 x fine-tuned ModernBERT (ONNX, CPU) + 0.7 x TF-IDF logistic regression, probabilities averaged.

No PyTorch at run time: ONNX Runtime runs the exported transformer (exact export, checked against PyTorch) and the light
`tokenizers` library splits the text. Files come from the Hugging Face repo (or a local folder with the same layout):
  config.json, tokenizer.json, onnx/model.onnx, tfidf/l1_logreg.joblib
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

REPO = "Vidhyamadineni/legal-citation-classifier"
FILES = ["config.json", "tokenizer.json", "onnx/model.onnx", "tfidf/l1_logreg.joblib"]
MAX_LEN = 1536
WEIGHT = 0.3  # share of the transformer in the average, chosen on the validation split


def fetch(source: str = REPO) -> Path:
    if Path(source).is_dir():
        return Path(source)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(source, allow_patterns=FILES))


class Predictor:
    def __init__(self, folder: Path):
        cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        self.labels = [cfg["id2label"][str(i)] for i in range(len(cfg["id2label"]))]
        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        if hasattr(self.tok, "no_padding"):  # one passage at a time: never pad
            self.tok.no_padding()
        self.tok.enable_truncation(MAX_LEN, strategy="only_second")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.sess = ort.InferenceSession(str(folder / "onnx" / "model.onnx"), opts, providers=["CPUExecutionProvider"])
        saved = joblib.load(folder / "tfidf" / "l1_logreg.joblib")
        self.vec, self.lr = saved["vectorizer"], saved["model"]
        self.order = [list(self.lr.classes_).index(lab) for lab in self.labels]

    def transformer_probs(self, cited_case: str, passage: str) -> np.ndarray:
        if cited_case:
            enc = self.tok.encode(cited_case, passage)
        else:
            self.tok.enable_truncation(MAX_LEN, strategy="longest_first")
            enc = self.tok.encode(passage)
            self.tok.enable_truncation(MAX_LEN, strategy="only_second")
        feed = {"input_ids": np.array([enc.ids], dtype=np.int64),
                "attention_mask": np.array([enc.attention_mask], dtype=np.int64)}
        logits = self.sess.run(["logits"], feed)[0][0]
        e = np.exp(logits - logits.max())
        return e / e.sum()

    def predict(self, cited_case: str, passage: str) -> dict[str, dict[str, float]]:
        """Probabilities per class: the average (what the demo shows) and each model on its own."""
        passage, cited_case = (passage or "").strip(), (cited_case or "").strip()
        if not passage:
            return {}
        p_tf = self.transformer_probs(cited_case, passage)
        p_lr = self.lr.predict_proba(self.vec.transform([passage]))[0][self.order]
        avg = WEIGHT * p_tf + (1 - WEIGHT) * p_lr
        return {name: {lab: float(x) for lab, x in zip(self.labels, p)}
                for name, p in (("average", avg), ("modernbert", p_tf), ("tfidf", p_lr))}
