| Model (test) | macro-F1 | weighted-F1 | accuracy | val macro-F1 |
|---|---|---|---|---|
| TF-IDF + linear SVM | 0.382 | 0.503 | 0.509 | 0.421 |
| Fine-tuned transformer | 0.374 | 0.496 | 0.500 | 0.431 |
| Average of both (w=0.3) | 0.395 | 0.528 | 0.536 | 0.460 |

Difference in test macro-F1 against the linear SVM, group bootstrap (1,000 resamples), 95% interval:

- transformer: -0.010 [-0.056, +0.039], better in 34% of resamples
- ensemble: +0.012 [-0.023, +0.050], better in 73% of resamples
