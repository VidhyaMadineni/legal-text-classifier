"""Compare the fine-tuned transformer with the TF-IDF models, and try a simple average of the two.

- Average: p = w * p_transformer + (1 - w) * p_tfidf_logreg. The weight w is chosen on the validation split only.
- Is a gap real? Group bootstrap on the test split: resample whole groups (rows that share a passage or a cited case),
  1,000 times, and report the 95% interval of the macro-F1 difference against the TF-IDF linear SVM.

Run (after legalclf.predict_errors):  python -m legalclf.ensemble --pred results/<slug>
"""

from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from . import config
from .baselines import labels_by_frequency
from .data import link_groups, load_with_splits, model_input
from .evaluate import evaluate, plot_confusion, save_json, table_row
from .tracking import log_run


def tfidf_outputs(part: pd.DataFrame, name: str, labels: list[str]):
    saved = joblib.load(config.MODELS_DIR / f"{name}.joblib")
    x = saved["vectorizer"].transform(model_input(part, saved["with_title"]))
    m = saved["model"]
    if not hasattr(m, "predict_proba"):
        return m.predict(x), None
    order = [list(m.classes_).index(lab) for lab in labels]
    return m.predict(x), m.predict_proba(x)[:, order]


def group_bootstrap(y, preds: dict, groups, labels, n=1000, seed=config.SEED) -> dict:
    """95% interval of macro-F1(model) - macro-F1(svm), resampling whole groups."""
    rng = np.random.default_rng(seed)
    rows_by_group = pd.Series(np.arange(len(y))).groupby(np.asarray(groups)).apply(list).tolist()
    diffs = {k: [] for k in preds if k != "svm"}
    for _ in range(n):
        idx = np.concatenate([rows_by_group[g] for g in rng.integers(0, len(rows_by_group), len(rows_by_group))])
        base = f1_score(y[idx], preds["svm"][idx], labels=labels, average="macro", zero_division=0)
        for k in diffs:
            diffs[k].append(f1_score(y[idx], preds[k][idx], labels=labels, average="macro", zero_division=0) - base)
    return {k: {"mean": float(np.mean(v)), "low": float(np.percentile(v, 2.5)), "high": float(np.percentile(v, 97.5)),
                "share_above_0": float(np.mean(np.array(v) > 0))} for k, v in diffs.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="results/<slug> (reads <slug>_val/_test_predictions.csv)")
    args = ap.parse_args()

    df = load_with_splits()
    df["group"] = link_groups(df).to_numpy()
    labels = labels_by_frequency(df)
    parts, out = {}, {}
    for split in ("val", "test"):
        part = df[df["split"] == split].reset_index(drop=True)
        tf = pd.read_csv(f"{args.pred}_{split}_predictions.csv")
        assert (tf["case_id"].to_numpy() == part["case_id"].to_numpy()).all(), "row order differs"
        _, p_lr = tfidf_outputs(part, "l1_logreg", labels)
        svm, _ = tfidf_outputs(part, "l1_linearsvc", labels)
        p_tf = tf[[f"p_{lab}" for lab in labels]].to_numpy()
        parts[split] = part
        out[split] = {"y": part["label"].to_numpy(), "p_tf": p_tf, "p_lr": p_lr, "svm": svm}

    def blend(split, w):
        p = w * out[split]["p_tf"] + (1 - w) * out[split]["p_lr"]
        return np.array(labels)[p.argmax(1)]

    grid = [round(float(w), 2) for w in np.arange(0, 1.01, 0.05)]
    val_scores = {w: evaluate(out["val"]["y"], blend("val", w), labels)["macro_f1"] for w in grid}
    w = max(val_scores, key=val_scores.get)
    print("val macro-F1 by weight:", {k: round(v, 3) for k, v in val_scores.items()})

    te = out["test"]
    preds = {"svm": te["svm"], "transformer": np.array(labels)[te["p_tf"].argmax(1)], "ensemble": blend("test", w)}
    results = {k: evaluate(te["y"], p, labels) for k, p in preds.items()}
    boot = group_bootstrap(te["y"], preds, parts["test"]["group"].to_numpy(), labels)

    name = f"L3 ensemble transformer+tfidf logreg (w={w})"
    save_json(results["ensemble"], config.RESULTS_DIR / "l3_ensemble_test.json")
    png = config.RESULTS_DIR / "l3_ensemble_confusion.png"
    plot_confusion(results["ensemble"], png, f"{name} (test)")
    v = evaluate(out["val"]["y"], blend("val", w), labels)
    log_run(name, {"level": 3, "weight": w, "transformer_preds": args.pred.split("/")[-1]}, v, results["ensemble"], (png,))

    lines = ["| Model (test) | macro-F1 | weighted-F1 | accuracy | val macro-F1 |", "|---|---|---|---|---|",
             f"{table_row('TF-IDF + linear SVM', results['svm'])} "
             f"{evaluate(out['val']['y'], out['val']['svm'], labels)['macro_f1']:.3f} |",
             f"{table_row('Fine-tuned transformer', results['transformer'])} {val_scores[1.0]:.3f} |",
             f"{table_row(f'Average of both (w={w})', results['ensemble'])} {val_scores[w]:.3f} |", "",
             "Difference in test macro-F1 against the linear SVM, group bootstrap (1,000 resamples), 95% interval:", ""]
    lines += [f"- {k}: {b['mean']:+.3f} [{b['low']:+.3f}, {b['high']:+.3f}], better in {b['share_above_0']:.0%} of resamples"
              for k, b in boot.items()]
    (config.RESULTS_DIR / "level3_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (config.RESULTS_DIR / "level3_summary.json").write_text(json.dumps(
        {"weight": w, "val_by_weight": val_scores, "bootstrap": boot,
         "test": {k: {m: r[m] for m in ("macro_f1", "weighted_f1", "accuracy")} for k, r in results.items()},
         "per_class_f1": {k: {lab: r["per_class"][lab]["f1"] for lab in labels} for k, r in results.items()}},
        indent=2), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
