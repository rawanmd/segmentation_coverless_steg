import numpy as np
import pytest

from validation.dev import methods
from validation.layout import contrasts


def test_global_contrast_order():
    y, x = np.indices((32, 32))
    for j, pattern in enumerate((x < 16, y < 16, abs(y - 15.5) > 8, (x < 16) == (y < 16), abs(x - 15.5) > 8)):
        expected = np.zeros(5)
        expected[j] = 16.
        np.testing.assert_array_equal(contrasts(pattern.astype(float)), expected)
    with pytest.raises(ValueError):
        contrasts(np.zeros((3, 3)))


def test_isolated_sender_factors():
    variants = methods()
    for name in ("W1", "W2"):
        spec = variants[name]
        rec = {spec.field: np.array([1., -2, 3, -4, 5]), "E": .5, "B": .25, "quad_surv": .125}
        for suffix, factor in [("_margin", 1.), ("_E", .5), ("_B", .25), ("", .125)]:
            candidate = variants[name + suffix]
            assert candidate.bits(rec) == "10101"
            np.testing.assert_array_equal(candidate.margins(rec), np.arange(1, 6) * factor)
        assert not variants[name + "_first"].ranked
