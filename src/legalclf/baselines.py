"""Level 0 (dummy floors) and level 1 (TF-IDF + linear models).

C is chosen on the validation split only; the test split is scored once, for the chosen setting of each model.
Run: python -m legalclf.baselines
"""

from __future__ import annotations

import json
import time

import joblib
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from . import config
from .data import load_with_splits, model_input
from .evaluate import evaluate, plot_confusion, save_json, table_row
from .tracking import log_run

GRIDS = {
    "logreg": [0.3, 1.0, 3.0, 10.0],
    "linearsvc": [0.03, 0.1, 0.3, 1.0],
}


def make_model(kind: str, c: float):
    if kind == "logreg":
        return LogisticRegression(C=c, class_weight="balanced", max_iter=3000, random_state=config.SEED)
    return LinearSVC(C=c, class_weight="balanced", random_state=config.SEED)


def labels_by_frequency(df) -> list[str]:
    return df.loc[df["split"] == "train", "label"].value_counts().index.tolist()


def main() -> None:
    df = load_with_splits()
    labels = labels_by_frequency(df)
    tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))
    print(f"train {len(tr)}  val {len(va)}  test {len(te)}")
    out = config.RESULTS_DIR
    summary = []

    for strategy in ("most_frequent", "stratified"):
        m = DummyClassifier(strategy=strategy, random_state=config.SEED).fit(tr["text"], tr["label"])
        v, t = evaluate(va["label"], m.predict(va["text"]), labels), evaluate(te["label"], m.predict(te["text"]), labels)
        name = f"L0 dummy {strategy}"
        log_run(name, {"level": 0, "strategy": strategy}, v, t)
        summary.append({"name": name, "val": v, "test": t})
        print(table_row(name, t))

    for with_title in (False, True):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True)
        t0 = time.time()
        x_tr = vec.fit_transform(model_input(tr, with_title))
        x_va, x_te = vec.transform(model_input(va, with_title)), vec.transform(model_input(te, with_title))
        print(f"tfidf with_title={with_title}: {x_tr.shape[1]} features, {time.time() - t0:.0f}s")
        for kind, grid in GRIDS.items():
            best = None
            for c in grid:
                t0 = time.time()
                m = make_model(kind, c).fit(x_tr, tr["label"])
                v = evaluate(va["label"], m.predict(x_va), labels)
                print(f"  {kind} C={c} title={with_title}: val macro-F1 {v['macro_f1']:.3f} ({time.time() - t0:.0f}s)")
                if best is None or v["macro_f1"] > best[1]["macro_f1"]:
                    best = (c, v, m)
            c, v, m = best
            t = evaluate(te["label"], m.predict(x_te), labels)
            name = f"L1 tfidf+{kind}{' +title' if with_title else ''}"
            slug = f"l1_{kind}{'_title' if with_title else ''}"
            save_json(t, out / f"{slug}_test.json")
            png = out / f"{slug}_confusion.png"
            plot_confusion(t, png, f"{name} (test, C={c})")
            log_run(name, {"level": 1, "model": kind, "C": c, "with_title": with_title, "ngram": "1-2", "min_df": 2,
                           "class_weight": "balanced"}, v, t, (png,))
            summary.append({"name": name, "C": c, "val": v, "test": t})
            print(table_row(name, t), f"(C={c}, val {v['macro_f1']:.3f})")
            config.MODELS_DIR.mkdir(exist_ok=True)
            joblib.dump({"vectorizer": vec, "model": m, "labels": labels, "with_title": with_title},
                        config.MODELS_DIR / f"{slug}.joblib")

    lines = ["| Model | test macro-F1 | test weighted-F1 | test accuracy | val macro-F1 |", "|---|---|---|---|---|"]
    lines += [f"{table_row(s['name'], s['test'])} {s['val']['macro_f1']:.3f} |" for s in summary]
    (out / "level01_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "level01_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
