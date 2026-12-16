import numpy as np
import pytest

torch = pytest.importorskip("torch")  # torch is only installed where the fine-tuning runs (not in CI)

from legalclf.finetune import LengthBatches, class_weights, predict  # noqa: E402


def test_length_batches_cover_every_row_once_and_reshuffle():
    lengths = [5, 50, 7, 300, 12, 9, 80, 3, 60, 40, 22, 11]
    lb = LengthBatches(lengths, size=4, shuffle=True)
    e1, e2 = lb.batches(), lb.batches()
    assert sorted(i for b in e1 for i in b) == list(range(12))
    assert e1 != e2  # a new order every epoch
    ev = LengthBatches(lengths, size=4, shuffle=False).batches()
    flat = [i for b in ev for i in b]
    assert [lengths[i] for i in flat] == sorted(lengths)  # evaluation: by length


def test_predict_returns_rows_in_original_order():
    lengths = [9, 2, 7, 1, 5]

    class Loader:  # rows come out in length order: 3, 1, 4, 2, 0
        batch_sampler = LengthBatches(lengths, size=2, shuffle=False)

        def __iter__(self):
            for b in self.batch_sampler:
                ids = torch.tensor([[r] for r in b])
                yield ids, torch.ones_like(ids), torch.zeros(len(b)), torch.tensor(b)

    class Model(torch.nn.Module):  # predicts class = row number % 3
        def forward(self, input_ids, attention_mask):
            logits = torch.nn.functional.one_hot(input_ids[:, 0] % 3, 3).float() * 10
            return type("Out", (), {"logits": logits})()

    preds, probs = predict(Model(), Loader(), "cpu")
    assert preds.tolist() == [0, 1, 2, 0, 1]
    assert probs.shape == (5, 3)


def test_weights_average_one_per_row_and_rare_classes_weigh_more():
    y = np.array([0] * 90 + [1] * 9 + [2] * 1)
    for mode in ("sqrt", "balanced"):
        w = class_weights(y, 3, mode).numpy()
        counts = np.bincount(y)
        assert (w * counts).sum() / counts.sum() == pytest.approx(1.0)
        assert w[2] > w[1] > w[0]
    assert np.allclose(class_weights(y, 3, "none").numpy(), 1.0)


def test_sqrt_is_softer_than_balanced():
    y = np.array([0] * 90 + [1] * 10)
    s, b = class_weights(y, 2, "sqrt").numpy(), class_weights(y, 2, "balanced").numpy()
    assert s[1] / s[0] < b[1] / b[0]
