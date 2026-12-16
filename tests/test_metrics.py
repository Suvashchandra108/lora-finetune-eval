import numpy as np

from lora_eval.behavior import judge, load_cases
from lora_eval.metrics import accuracy, confusion, ece, macro_f1, per_class_f1


def test_perfect_predictions():
    y = [0, 1, 2, 2]
    assert accuracy(y, y) == 1.0
    assert macro_f1(y, y, 3) == 1.0
    assert confusion(y, y, 3) == [[1, 0, 0], [0, 1, 0], [0, 0, 2]]


def test_f1_known_values():
    y = [0, 0, 1, 1]
    p = [0, 1, 1, 1]
    f = per_class_f1(y, p, 2)
    assert np.isclose(f[0], 2 / 3) and np.isclose(f[1], 0.8)


def test_ece_zero_when_calibrated_and_positive_when_overconfident():
    probs = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert ece(probs, [0, 1]) == 0.0
    over = np.array([[0.99, 0.01]] * 10)
    assert np.isclose(ece(over, [0] * 5 + [1] * 5), 0.49)


def test_behavior_judging():
    assert judge({"type": "MFT", "expect": "joy"}, "joy", None)
    assert not judge({"type": "INV"}, "joy", "anger")
    assert judge({"type": "DIR", "away_from": "joy"}, "joy", "sadness")


def test_cases_file_is_well_formed():
    cases = load_cases()
    assert len(cases) >= 30
    for c in cases:
        assert c["type"] in {"MFT", "INV", "DIR"}
        if c["type"] != "MFT":
            assert "edited" in c
