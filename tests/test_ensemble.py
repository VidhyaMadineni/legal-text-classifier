import numpy as np

from legalclf.ensemble import group_bootstrap


def test_bootstrap_identical_model_gives_zero_and_better_model_gives_positive():
    labels = ["a", "b"]
    y = np.array(["a", "b"] * 20)
    groups = np.repeat(np.arange(10), 4)
    svm = np.array(["a"] * 40)  # always "a"
    out = group_bootstrap(y, {"svm": svm, "same": svm.copy(), "perfect": y.copy()}, groups, labels, n=200)
    assert out["same"]["low"] == out["same"]["high"] == 0.0
    assert out["perfect"]["low"] > 0 and out["perfect"]["share_above_0"] == 1.0
