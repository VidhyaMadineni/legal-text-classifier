# Legal Citation Classifier

When an Australian court judgment cites an earlier case, it treats that case in a particular way: it may simply **cite**
it, **apply** it, **follow** it, **distinguish** it, and so on. This project predicts that treatment from the passage
around the citation.

**In short:** a leak-free grouped split, baselines, frozen embeddings, two fine-tuned transformers (Legal-BERT, ModernBERT)
and an average of a transformer with TF-IDF. Best test macro-F1: **0.395** (ModernBERT + TF-IDF average), against 0.382
for a tuned TF-IDF linear SVM and 0.065 for always answering "cited". The gain over TF-IDF is small and not certain
(bootstrap interval below), and the write-up says so.

**Model:** [huggingface.co/Vidhyamadineni/legal-citation-classifier](https://huggingface.co/Vidhyamadineni/legal-citation-classifier)
(fine-tuned weights, ONNX export, TF-IDF model, model card). **Live demo:** [vidhya-legal-citation-classifier.streamlit.app](https://vidhya-legal-citation-classifier.streamlit.app/) (code in `demo/`; first load takes about a minute).

## Results (test split, 3,132 rows; every setting chosen on the validation split only)

| Model | macro-F1 | weighted-F1 | accuracy |
|---|---|---|---|
| Always "cited" (floor) | 0.065 | 0.318 | 0.486 |
| Random guess in class proportions (floor) | 0.104 | 0.301 | 0.306 |
| TF-IDF (word 1-2 grams) + logistic regression | 0.359 | 0.511 | 0.514 |
| **TF-IDF (word 1-2 grams) + linear SVM** | **0.382** | 0.503 | 0.509 |
| same two models, cited case name added to the text | 0.351 / 0.371 | | |
| Frozen bge-small embeddings + logistic regression (text only / with case name) | 0.190 / 0.207 | 0.255 / 0.257 | 0.224 / 0.226 |
| Fine-tuned Legal-BERT (first 512 tokens, class-weighted loss, 4 epochs, RTX 5060, 32 min) | 0.326 | 0.466 | 0.460 |
| Fine-tuned ModernBERT-base (up to 1,536 tokens, class-weighted loss, best of 5 epochs, RTX 5060, 100 min) | 0.374 | 0.496 | 0.500 |
| **Average: 0.3 x ModernBERT + 0.7 x TF-IDF logistic regression (probabilities)** | **0.395** | **0.528** | **0.536** |

Validation macro-F1 (what every choice was made on): TF-IDF SVM 0.421, ModernBERT 0.431, average 0.460.

**Is the difference real?** Test macro-F1 minus the linear SVM's, resampling whole groups of the test split 1,000 times
(95% interval): ModernBERT -0.010 [-0.056, +0.039]; average +0.012 [-0.023, +0.050], better in 73% of resamples. So on
this test set the transformer alone is level with TF-IDF, and the average is probably a little better but not certainly.

- Both linear models use `class_weight="balanced"`, so rare classes are not ignored; C was picked on validation macro-F1.
- Adding the cited case's name did not help: the name says which case is cited, not how it is treated.
- Legal-BERT (0.326) was below TF-IDF. It reads only the first 512 tokens, and 34% of the passages are longer; the words
  that show the treatment ("applied", "followed", ...) are spread across the whole passage, and keeping only the first
  2,000 characters, or a window around the citation, keeps about half of them (measured on the real data). Its validation
  score was also still rising at epoch 4 (0.271, 0.334, 0.353, 0.373).
- ModernBERT reads up to 1,536 tokens (about 95% of passages) and closed most of that gap: validation 0.266, 0.345, 0.405,
  0.431, 0.422 over 5 epochs (epoch 4 kept). It is better than TF-IDF on "distinguished" (0.40 vs 0.27) and "related"
  (0.45 vs 0.33), worse on "affirmed" (0.54 vs 0.76), where one word in the passage is enough and TF-IDF finds it.
  Because the two models make different mistakes, their average beats both; the weight (0.3) was picked on validation.
- Frozen embeddings scored lowest (0.190): one general-purpose vector per passage loses the wording that separates
  "applied" from "considered".
- Per class (linear SVM): cited 0.67, referred to 0.42, applied 0.30, followed 0.31, considered 0.31, discussed 0.30,
  distinguished 0.27, related 0.33, approved 0.15, affirmed 0.76. Most mistakes go to "cited": 25-50% of every other
  class (except affirmed) is predicted as "cited" (left column below). "Affirmed" is easy (0.89 recall) because those
  passages usually say "affirmed" outright.

![Confusion matrix, linear SVM](results/figures/l1_linearsvc_confusion.png)

![Confusion matrix, ModernBERT + TF-IDF average](results/figures/l3_ensemble_confusion.png)

## What the mistakes look like (ModernBERT, test split)

1,565 of 3,132 test passages are wrong. Reading them:

- **The classes overlap.** 66% of the mistakes involve "cited" (as the true or the predicted class), and 45% are swaps
  among cited / referred to / applied. Many of these passages read the same way: "The test for leave to appeal is well
  established: *Décor Corp v Dart* ..." is labelled "referred to"; the model said "applied", and a reader could too. The
  label is the judgment's own classification of the citation, and the passage does not always show it.
- **Long passages are harder:** accuracy 0.52 for passages up to 2,000 characters, 0.46 for longer ones (35% of test).
- **The model is over-confident:** 39% of its wrong answers have a confidence of 0.8 or more. Its probabilities should
  not be read as certainty without calibration.
- **Rare classes stay weak:** "approved" (108 rows in all) scores about 0.1 with every model.

## Limits

- One test split of 3,132 rows; small differences (about 0.01-0.02 macro-F1) are within the bootstrap noise.
- ModernBERT was trained once (one seed); a second seed could move it by about as much as the gaps above.
- The best TF-IDF settings sit at the edge of the C grid (logistic regression C=10, SVM C=1).
- Federal Court of Australia judgments from 2006-2009 only; not tested on other courts or other countries.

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
python -m legalclf.finetune --model answerdotai/ModernBERT-base --max-len 1536 --epochs 5 --batch 4 --accum 4 --lr 5e-5
python -m legalclf.predict_errors --model-dir models/<run> --max-len 1536   # val/test predictions, one row per passage
python -m legalclf.ensemble --pred results/<run>    # average with TF-IDF, weight on validation, bootstrap vs the SVM
python -m legalclf.export_onnx --model-dir models/<run>   # ONNX for the CPU demo (+ int8 try, checked against fp32)
streamlit run demo/streamlit_app.py                         # demo (pip install -r demo/requirements.txt; no PyTorch)
pytest -q
```

## Layout

```
src/legalclf/  config.py  data.py (load, group split)  evaluate.py (one evaluation for all models)  tracking.py (MLflow)
               baselines.py (floors, TF-IDF + linear models)  embed.py (frozen bge-small + logistic regression)
               finetune.py (fine-tune a transformer, GPU)  predict_errors.py (predictions for error analysis)
               ensemble.py (transformer + TF-IDF average, group bootstrap)
               export_onnx.py (ONNX export + int8 check)
demo/          Streamlit demo: ONNX Runtime + tokenizers + TF-IDF, CPU only (predictor.py has the model code)
results/       level01_table.md, level2_table.md, level3_table.md, figures/
tests/         unit tests on small made-up data
data/          README.md (source), splits.csv
```

## Demo, and why it runs ONNX

The demo runs on a free CPU host with limited memory, so it does not load PyTorch: the fine-tuned model is exported to
ONNX (`legalclf.export_onnx`), whose outputs match PyTorch to within 3e-5, and run with ONNX Runtime; the text is split with
the small `tokenizers` library (same token ids as the training tokenizer, checked). On 150 test passages the demo's
labels match the pipeline's average on every row; it uses about 0.9 GB of memory and 1-2 s per passage. Shrinking the
model to int8 (151 MB instead of 599 MB) was tried and rejected: it changed the predicted class on about a third of the
passages (agreement 0.62-0.68 across four quantisation settings).
