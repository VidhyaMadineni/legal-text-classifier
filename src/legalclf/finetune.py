"""Level 3: fine-tune a transformer (GPU). Plain PyTorch loop so every step is visible.

- Input: the cited case's name and the passage as a sentence pair; only the passage is cut when it is too long.
- Loss: cross-entropy with class weights (rare classes count more), so the model does not just learn "cited".
- Each epoch is scored on the validation split; the best epoch is kept. The test split is scored once, at the end.

Smoke test:  python -m legalclf.finetune --limit 300 --epochs 1
Full run:    python -m legalclf.finetune --model nlpaueb/legal-bert-base-uncased
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import config
from .baselines import labels_by_frequency
from .data import crop_around_citation, load_with_splits
from .evaluate import evaluate, plot_confusion, save_json, table_row
from .tracking import log_run


def class_weights(y: np.ndarray, n: int, mode: str) -> torch.Tensor:
    counts = np.bincount(y, minlength=n).astype(float)
    if mode == "none":
        w = np.ones(n)
    elif mode == "sqrt":  # softer than full balancing; full balancing tends to over-predict the tiny classes
        w = 1.0 / np.sqrt(counts)
    else:  # "balanced"
        w = 1.0 / counts
    w = w / (w * counts).sum() * counts.sum()  # average weight per row = 1
    return torch.tensor(w, dtype=torch.float32)


def make_loader(tok, df, label_ids, args, shuffle):
    titles = df["title"].tolist() if args.with_title else None
    texts = df["text"].tolist()
    if args.window == "citation":
        texts = [crop_around_citation(t, x, args.window_chars) for t, x in zip(df["title"], texts)]
    enc = tok(titles, texts, truncation="only_second", max_length=args.max_len) if titles else \
        tok(texts, truncation=True, max_length=args.max_len)
    items = [{"input_ids": enc["input_ids"][i], "labels": int(label_ids[i]), "row": i} for i in range(len(df))]

    def collate(batch):
        width = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), width), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for i, b in enumerate(batch):
            ids[i, : len(b["input_ids"])] = torch.tensor(b["input_ids"])
            mask[i, : len(b["input_ids"])] = 1
        return ids, mask, torch.tensor([b["labels"] for b in batch]), torch.tensor([b["row"] for b in batch])

    size = args.batch if shuffle else args.batch * 2
    sampler = LengthBatches([len(i["input_ids"]) for i in items], size, shuffle)
    return DataLoader(items, batch_sampler=sampler, collate_fn=collate)


class LengthBatches:
    """Batches of similar-length rows, so little padding is computed (most passages are far shorter than the longest).

    Training: every epoch the rows are reshuffled, sorted by length inside chunks of 50 batches, and the batch order is
    shuffled, so batches differ from epoch to epoch. Evaluation: plain length order (predict() puts rows back in place).
    """

    def __init__(self, lengths: list[int], size: int, shuffle: bool, seed: int = config.SEED):
        self.lengths, self.size, self.shuffle = np.asarray(lengths), size, shuffle
        self.rng = np.random.default_rng(seed)

    def batches(self) -> list[list[int]]:
        n = len(self.lengths)
        idx = self.rng.permutation(n) if self.shuffle else np.arange(n)
        chunk = self.size * 50 if self.shuffle else n
        ordered = np.concatenate([part[np.argsort(self.lengths[part], kind="stable")]
                                  for part in (idx[s: s + chunk] for s in range(0, n, chunk))])
        out = [ordered[s: s + self.size].tolist() for s in range(0, n, self.size)]
        if self.shuffle:
            self.rng.shuffle(out)
        return out

    def __iter__(self):
        return iter(self.batches())

    def __len__(self) -> int:
        return (len(self.lengths) + self.size - 1) // self.size


@torch.no_grad()
def predict(model, loader, device):
    """Predicted class and probabilities per row, in the ORIGINAL row order (the loader batches rows by length)."""
    model.eval()
    n = len(loader.batch_sampler.lengths)
    preds, probs = np.zeros(n, dtype=int), None
    for ids, mask, _, rows in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits.float()
        p = torch.softmax(logits, -1).cpu().numpy()
        probs = np.zeros((n, p.shape[1]), dtype=np.float32) if probs is None else probs
        probs[rows.numpy()] = p
        preds[rows.numpy()] = p.argmax(-1)
    return preds, probs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="nlpaueb/legal-bert-base-uncased")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--weights", choices=["none", "sqrt", "balanced"], default="sqrt")
    ap.add_argument("--with-title", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--window", choices=["head", "citation"], default="head",
                    help="head = first 512 tokens; citation = ~2,000 characters around the cited case")
    ap.add_argument("--window-chars", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=0, help="use only N train rows (smoke test)")
    ap.add_argument("--name", default="")
    args = ap.parse_args()

    # Transformers 5 turns "hub kernels" on by default: it would download extra GPU code from the Hub at run time.
    # Every from_pretrained below passes use_kernels=False, so only the installed code runs (train()/eval() then never
    # re-enable it).
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = load_with_splits()
    labels = labels_by_frequency(df)
    lab2id = {lab: i for i, lab in enumerate(labels)}
    tr, va, te = (df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test"))
    if args.limit:
        tr, va, te = tr.sample(args.limit, random_state=1), va.head(args.limit // 3), te.head(args.limit // 3)
    y_tr, y_va, y_te = (d["label"].map(lab2id).to_numpy() for d in (tr, va, te))

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=lab2id, use_kernels=False).to(device)
    dl_tr = make_loader(tok, tr, y_tr, args, shuffle=True)
    dl_va, dl_te = make_loader(tok, va, y_va, args, False), make_loader(tok, te, y_te, args, False)

    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights(y_tr, len(labels), args.weights).to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = math.ceil(len(dl_tr) / args.accum) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)

    name = args.name or (f"L3 {args.model.split('/')[-1]}{' +title' if args.with_title else ''} w={args.weights}"
                         f" win={args.window} ep={args.epochs}")
    slug = name.lower().replace(" ", "_").replace("+", "").replace("=", "").replace("/", "_")
    out_dir = config.MODELS_DIR / slug
    best = {"f1": -1.0}
    history = []
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for step, (ids, mask, y, _) in enumerate(dl_tr, 1):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
            loss = loss_fn(logits.float(), y.to(device)) / args.accum
            loss.backward()
            running += loss.item() * args.accum
            if step % args.accum == 0 or step == len(dl_tr):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
            if step % 200 == 0:
                print(f"  epoch {epoch} step {step}/{len(dl_tr)} loss {running / step:.3f} ({time.time() - t0:.0f}s)",
                      flush=True)
        pred, _ = predict(model, dl_va, device)
        v = evaluate([labels[i] for i in y_va], [labels[i] for i in pred], labels)
        history.append({"epoch": epoch, "train_loss": running / len(dl_tr), "val_macro_f1": v["macro_f1"],
                        "val_accuracy": v["accuracy"], "seconds": round(time.time() - t0)})
        print(f"epoch {epoch}: train loss {running / len(dl_tr):.3f}  val macro-F1 {v['macro_f1']:.3f}  "
              f"acc {v['accuracy']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        if v["macro_f1"] > best["f1"]:
            best = {"f1": v["macro_f1"], "epoch": epoch, "val": v}
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)

    model = AutoModelForSequenceClassification.from_pretrained(out_dir, use_kernels=False).to(device)
    pred, _ = predict(model, dl_te, device)
    t = evaluate([labels[i] for i in y_te], [labels[i] for i in pred], labels)
    minutes = (time.time() - t_start) / 60
    save_json(t, config.RESULTS_DIR / f"{slug}_test.json")
    (config.RESULTS_DIR / f"{slug}_history.json").write_text(json.dumps(
        {"args": vars(args), "best_epoch": best["epoch"], "history": history, "minutes": round(minutes, 1),
         "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}, indent=2), encoding="utf-8")
    png = config.RESULTS_DIR / f"{slug}_confusion.png"
    plot_confusion(t, png, f"{name} (test, best epoch {best['epoch']})")
    params = {"level": 3, "model": args.model, "epochs": args.epochs, "best_epoch": best["epoch"], "lr": args.lr,
              "batch": args.batch * args.accum, "max_len": args.max_len, "weights": args.weights,
              "with_title": args.with_title, "window": args.window, "limit": args.limit, "minutes": round(minutes, 1)}
    log_run(name, params, best["val"], t, (png,))
    print(table_row(name, t), f"{best['val']['macro_f1']:.3f} | best epoch {best['epoch']}, {minutes:.1f} min")


if __name__ == "__main__":
    main()
