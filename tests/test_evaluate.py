import pytest

from legalclf.evaluate import evaluate

LABELS = ["cited", "applied", "followed"]


def test_perfect_predictions():
    y = ["cited", "applied", "followed", "cited"]
    m = evaluate(y, y, LABELS)
    assert m["macro_f1"] == 1.0 and m["accuracy"] == 1.0


def test_majority_guess_has_high_accuracy_but_low_macro_f1():
    y_true = ["cited"] * 8 + ["applied", "followed"]
    y_pred = ["cited"] * 10
    m = evaluate(y_true, y_pred, LABELS)
    assert m["accuracy"] == pytest.approx(0.8)
    # cited F1 = 2*0.8*1/(1.8) = 0.889; the other two = 0 -> macro = 0.296
    assert m["macro_f1"] == pytest.approx(0.8889 / 3, abs=1e-3)
    assert m["per_class"]["applied"]["support"] == 1
    assert m["confusion"][0] == [8, 0, 0]
