# Legal Citation Classifier

When an Australian court judgment cites an earlier case, it treats that case in a particular way: it may simply **cite**
it, **apply** it, **follow** it, **distinguish** it, and so on. This project predicts that treatment from the passage
around the citation.

**Status: in progress.** Done so far: data loading, a leak-free train / validation / test split, one shared evaluation,
baselines, frozen embeddings, a first fine-tuned transformer (Legal-BERT). Running now: a long-input model (ModernBERT).

## Results so far (test split, 3,132 rows; settings chosen on the validation split only)

| Model | macro-F1 | weighted-F1 | accuracy |
|---|---|---|---|
| Always "cited" (floor) | 0.065 | 0.318 | 0.486 |
| Random guess in class proportions (floor) | 0.104 | 0.301 | 0.306 |
| TF-IDF (word 1-2 grams) + logistic regression | 0.359 | 0.511 | 0.514 |
| **TF-IDF (word 1-2 grams) + linear SVM** | **0.382** | 0.503 | 0.509 |
| same two models, cited case name added to the text | 0.351 / 0.371 | | |
| Frozen bge-small embeddings + logistic regression (text only / with case name) | 0.190 / 0.207 | 0.255 / 0.257 | 0.224 / 0.226 |
| Fine-tuned Legal-BERT (first 512 tokens, class-weighted loss, 4 epochs, RTX 5060, 32 min) | 0.326 | 0.466 | 0.460 |

- Both linear models use `class_weight="balanced"`, so rare classes are not ignored; C was picked on validation macro-F1.
- Adding the cited case's name did not help: the name says which case is cited, not how it is treated.
- The fine-tuned Legal-BERT did **not** beat the TF-IDF linear SVM (0.326 vs 0.382). Its validation score was still
  rising at epoch 4 (0.271, 0.334, 0.353, 0.373), so it was not fully trained. One likely reason: it reads only the first
  512 tokens, and 34% of the passages are longer. The words that show the treatment ("applied", "followed", ...) are spread
  across the whole passage: keeping only the first 2,000 characters, or a window around the citation, keeps about half of
  them (measured on the real data). Next run: ModernBERT-base, which reads up to 1,536 tokens (about 95% of passages).
- Frozen embeddings scored lowest (0.190): one general-purpose vector per passage loses the wording that separates
  "applied" from "considered".
- Per class (linear SVM): cited 0.67, referred to 0.42, applied 0.30, followed 0.31, considered 0.31, discussed 0.30,
  distinguished 0.27, related 0.33, approved 0.15, affirmed 0.76. Most mistakes go to "cited": 25-50% of every other
  class (except affirmed) is predicted as "cited" (left column below). "Affirmed" is easy (0.89 recall) because those
  passages usually say "affirmed" outright.

![Confusion matrix, linear SVM](results/figures/l1_linearsvc_confusion.png)

Every run (parameters, validation and test scores, per-class F1, confusion matrix) is logged with MLflow
(`mlflow ui --backend-store-uri sqlite:///mlflow.db`).

## Data

24,809 passages (after dropping 176 empty ones) from the Legal Case Reports corpus (Federal Court of Australia). See
[data/README.md](data/README.md) for the source and license. The CSV is not in the repo.

10 classes, very unbalanced:

| class | rows | share |
|---|---|---|
| cited | 12,110 | 48.8% |
| referred to | 4,363 | 17.6% |
| applied | 2,438 | 9.8% |
| followed | 2,252 | 9.1% |
| considered | 1,699 | 6.8% |
| discussed | 1,018 | 4.1% |
| distinguished | 603 | 2.4% |
| related | 112 | 0.5% |
| approved | 108 | 0.4% |
| affirmed | 106 | 0.4% |

Because always answering "cited" is already right about half the time, the main metric is **macro-F1** (every class
counts the same), with per-class scores and a confusion matrix.

## The split (and why a random split would cheat)

One passage often cites several cases, so the same text appears in several rows with different labels: 44% of rows share
their text with another row. The same cited case also appears in many rows. A random split would put copies of the same
passage in both train and test.

So rows that share a cited case **or** a passage are linked into one group (union-find), and a group never crosses splits.
The split is stratified by class (`StratifiedGroupKFold`). The few very large groups (one holds 2,915 rows, 12% of the
data) always go to training. Result: train 18,821 / validation 2,856 / test 3,132 rows; every class is in every split;
no cited case and no passage appears in two splits (checked). The split is saved in `data/splits.csv` so every model uses
exactly the same rows.

## Run it

```bash
pip install -r requirements.txt && pip install -e .
python -m legalclf.data         # makes data/splits.csv (already committed)
python -m legalclf.baselines    # floors + TF-IDF models -> results/level01_table.md, MLflow runs
python -m legalclf.embed        # frozen embeddings + logistic regression (uses the GPU if there is one)
python -m legalclf.finetune --model nlpaueb/legal-bert-base-uncased   # fine-tune (needs torch + transformers + a GPU)
pytest -q
```

## Layout

```
src/legalclf/  config.py  data.py (load, group split)  evaluate.py (one evaluation for all models)  tracking.py (MLflow)
               baselines.py (floors, TF-IDF + linear models)  embed.py (frozen bge-small + logistic regression)
               finetune.py (fine-tune a transformer, GPU)
space/         Gradio demo for a Hugging Face Space
results/       level01_table.md, level2_table.md, figures/
tests/         unit tests on small made-up data
data/          README.md (source), splits.csv
```
