import json

import numpy as np
import pytest

from validation.persistence import best_iou, clean_features, project, strata


def test_project_odd_crop_and_area_resize():
    # 11 -> 10, 32 -> 29: floor the top and left offsets, matching exporter.
    m = np.zeros((11, 32), bool)
    m[0, 1] = m[-1, -1] = True
    crop = project(m, "crop", (10, 29))
    assert crop[0, 0] and crop.sum() == 1
    m = np.zeros((4, 4), bool)
    m[0, 0] = m[1, 1] = True
    expected = np.zeros((3, 3), bool)
    expected[0, 0] = True
    np.testing.assert_array_equal(project(m, "resize_jpeg", (3, 3)), expected)
    with pytest.raises(ValueError):
        project(m, "gamma", (3, 3))


def test_max_iou_and_invisible_cases():
    mask = np.array([[1, 0], [1, 0]], bool)
    candidates = [~mask, np.ones_like(mask)]
    assert best_iou(mask, candidates) == 0.5
    assert best_iou(mask, candidates + [mask]) == 1
    assert best_iou(mask, []) == 0
    assert best_iou(np.zeros_like(mask), candidates) is None


def test_clean_thresholds_and_first_maximum():
    masks = np.zeros((2, 4, 4), bool)
    masks[0, 0, :] = masks[1, 1, :] = True
    mask, row = clean_features((masks, np.array([.25, .25]), np.array([.965, .96]), np.array([.92, .99])))
    np.testing.assert_array_equal(mask, masks[0])
    assert row["safe"]
    assert row["energy"] == pytest.approx(.0625 / (.125 + 1e-12))
    assert row["background"] == pytest.approx(.25 / (.5 + 1e-6))
    result = strata([dict(**row, W1=np.int64(2), W2=1, best_iou=np.float64(.5), missing=False)], 2)
    json.dumps(result, allow_nan=False)
    assert result["no_visible_reference"] == 1
    assert result["total"]["persistent"] == 1
    assert result["total"]["flip_rate"] == {"W1": .4, "W2": .2}
    assert result["by_threshold"]["safe"]["below"] == {"n": 0}
    assert result["largest_safe_by_area"]["(0,0.25]"]["True"]["n"] == 1
