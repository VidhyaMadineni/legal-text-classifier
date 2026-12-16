# Legal Citation Classifier

When an Australian court judgment cites an earlier case, it treats that case in a particular way: it may simply **cite**
it, **apply** it, **follow** it, **distinguish** it, and so on. This project predicts that treatment from the passage
around the citation.

**Status: in progress.** Done so far: data loading, a leak-free train / validation / test split, one shared evaluation.
Next: baselines (TF-IDF + linear models), sentence-embedding features, then fine-tuning a transformer on a GPU.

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
pytest -q
```

## Layout

```
src/legalclf/  config.py  data.py (load, group split)  evaluate.py (one evaluation for all models)  tracking.py (MLflow)
tests/         unit tests on small made-up data
data/          README.md (source), splits.csv
```
