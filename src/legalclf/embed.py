"""Level 2: frozen sentence embeddings (BAAI/bge-small-en-v1.5) + logistic regression.

The embedding model is not trained here: each passage becomes one fixed 384-number vector (the [CLS] vector, L2-normalised,
as the bge model card says), and only a logistic regression is trained on top. Runs on the GPU when there is one
(about a minute for all 24,809 passages; the CPU took over an hour).
Embeddings are cached in .cache/ (inside the project). Same split, same evaluate() as level 1.
Run: python -m legalclf.embed
"""

from __future__ import annotations

import time

import numpy as np
from sklearn.linear_model import LogisticRegression

from . import config
from .baselines import labels_by_frequency
from .data import load_with_splits, model_input
from .evaluate import evaluate, plot_confusion, save_json, table_row
from .tracking import log_run

MODEL = "BAAI/bge-small-en-v1.5"
CACHE = config.ROOT / ".cache"
GRID = [0.3, 1.0, 3.0, 10.0]


def embed_all(texts: list[str], path, batch_size: int = 128) -> np.ndarray:
    if path.exists():
        return np.load(path)
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL, use_kernels=False).to(device).eval()  # no Hub kernels (see finetune.py)
    order = np.argsort([len(t) for t in texts])  # similar lengths together = less padding = faster
    vecs = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            idx = order[i: i + batch_size]
            enc = tok([texts[j] for j in idx], truncation=True, max_length=512, padding=True, return_tensors="pt").to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                cls = model(**enc).last_hidden_state[:, 0].float()
            vecs[idx] = torch.nn.functional.normalize(cls, dim=-1).cpu().numpy()
    print(f"embedded {len(texts)} texts on {device} in {time.time() - t0:.0f}s", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vecs)
    return vecs


def main() -> None:
    df = load_with_splits()
    labels = labels_by_frequency(df)
    rows = []
    for with_title in (False, True):
        x = embed_all(model_input(df, with_title), CACHE / f"emb_bge_small{'_title' if with_title else ''}.npy")
        idx = {s: (df["split"] == s).to_numpy() for s in ("train", "val", "test")}
        y = df["label"].to_numpy()
        best = None
        for c in GRID:
            m = LogisticRegression(C=c, class_weight="balanced", max_iter=3000, random_state=config.SEED)
            m.fit(x[idx["train"]], y[idx["train"]])
            v = evaluate(y[idx["val"]], m.predict(x[idx["val"]]), labels)
            print(f"  C={c} title={with_title}: val macro-F1 {v['macro_f1']:.3f}")
            if best is None or v["macro_f1"] > best[1]["macro_f1"]:
                best = (c, v, m)
        c, v, m = best
        t = evaluate(y[idx["test"]], m.predict(x[idx["test"]]), labels)
        name = f"L2 bge-small+logreg{' +title' if with_title else ''}"
        slug = f"l2_bge_logreg{'_title' if with_title else ''}"
        save_json(t, config.RESULTS_DIR / f"{slug}_test.json")
        png = config.RESULTS_DIR / f"{slug}_confusion.png"
        plot_confusion(t, png, f"{name} (test, C={c})")
        log_run(name, {"level": 2, "embedder": MODEL, "model": "logreg", "C": c, "with_title": with_title,
                       "class_weight": "balanced"}, v, t, (png,))
        rows.append(f"{table_row(name, t)} {v['macro_f1']:.3f} |")
        print(rows[-1], f"(C={c})")
    (config.RESULTS_DIR / "level2_table.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
