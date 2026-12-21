"""W1/W2 regression tests. The only disk data used are optional read-only exports."""

import math
from pathlib import Path

import h5py
import numpy as np
import pytest

from coverless_steg import H5Entry
from quadratic_adapters import (
    QuadraticMaskDCTAdapter as W2,
    QuadraticMaskDCTNoRampAdapter as W1,
    quadratic_mask_field,
    quadratic_survival,
)


def entry(*masks, stability=None, iou=None):
    seg = np.stack(masks)
    return {
        "height": seg.shape[1],
        "width": seg.shape[2],
        "segmentation": seg,
        "area": seg.sum(axis=(1, 2)),
        "stability_score": np.array(stability if stability is not None else [0.99] * len(seg)),
        "predicted_iou": np.array(iou if iou is not None else [0.95] * len(seg)),
    }


@pytest.fixture
def corner():
    # All five AC coefficients are strictly positive on this region.
    y, x = np.indices((32, 32))
    return (x < 5) & (y < 7)


@pytest.mark.parametrize("adapter", [W1, W2])
def test_independent_grid_cosine_signs_and_survival(adapter):
    # Overlapping masks and unequal cells. Only the first mask passes both
    # inclusive safety thresholds. The second gets half weight in W2.
    y, x = np.indices((37, 53))
    masks = [(x < 27) & (y < 13), (x >= 25) & (y >= 8) & (y < 29), (x >= 4) & (x < 23) & (y > 26)]
    raw = entry(*masks, stability=[0.965, 0.9575, 0.99], iou=[0.92, 0.99, 0.919])
    energies = [float(mask.mean()) ** 2 for mask in masks]
    weights = energies.copy()
    if adapter is W2:
        weights[1] /= 2
    field = sum(w * mask for w, mask in zip(weights, masks)) / sum(weights)
    grid = np.array([
        [field[i*37//32:(i+1)*37//32, j*53//32:(j+1)*53//32].mean() for j in range(32)]
        for i in range(32)
    ])
    np.testing.assert_allclose(quadratic_mask_field(raw, stability_ramp=adapter is W2), grid, atol=1e-13, rtol=0)
    basis = np.array([
        [math.sqrt((2 if k else 1) / 32) * math.cos(math.pi * (i + 0.5) * k / 32) for i in range(32)]
        for k in range(3)
    ])
    dct = basis @ grid @ basis.T
    expected = np.array([dct[0, 1], dct[1, 0], dct[2, 0], dct[1, 1], dct[0, 2]])
    uncovered = 1 - np.logical_or.reduce(masks).mean()
    sigma = energies[0] / (sum(energies) + 1e-12) * masks[1].mean() / (uncovered + 1e-6)
    assert quadratic_survival(raw) == pytest.approx(sigma, abs=1e-14)
    ad = adapter()
    bits, margins = ad.features(raw)
    assert bits == ad.encode_entry(raw) == "".join("1" if c > 0 else "0" for c in expected)
    # The frozen OpenCV transform is float32, the reference sum is float64.
    np.testing.assert_allclose(ad.coefficients(raw), expected, atol=3e-6, rtol=0)
    np.testing.assert_allclose(margins, abs(expected) * sigma, atol=3e-6, rtol=0)


@pytest.mark.parametrize("adapter", [W1, W2])
def test_zero_fields(adapter, corner):
    ad = adapter()
    for raw in ({}, {"segmentation": np.empty((0, 32, 32), bool)}, entry(np.zeros_like(corner))):
        bits, margins = ad.features(raw)
        assert bits == "00000"
        np.testing.assert_array_equal(margins, np.zeros(5))
    assert quadratic_survival(entry(np.ones_like(corner))) == pytest.approx(1 / (1 + 1e-12), abs=1e-14)
    borderline = entry(corner, stability=[0.95])
    assert W2().encode_entry(borderline) == "00000"
    bits, margins = W1().features(borderline)
    assert bits == "11111"
    np.testing.assert_array_equal(margins, np.zeros(5))


def test_mask_dimensions_and_metadata(corner):
    for shape in ((31, 32), (32, 31)):
        with pytest.raises(ValueError):
            W2().encode_entry(entry(np.ones(shape, bool)))
    for bad in ({"width": 33}, {"height": 33}, {"area": []}, {"stability_score": [0.98, 0.96]}, {"predicted_iou": 0.95}):
        with pytest.raises(ValueError):
            W2().features(entry(corner) | bad)


@pytest.mark.parametrize("ramp", [False, True])
def test_cutoff_after_normalization_without_redistribution(ramp):
    y, x = np.indices((100, 100))
    large = x < 50
    small = (x >= 90) & (y < 5)
    for n in (50, 51):
        small[5, 90] = n == 51
        grid = quadratic_mask_field(entry(large, small), stability_ramp=ramp)
        fraction = n**2 / (5000**2 + n**2)
        assert grid[0, -1] == pytest.approx(0 if n == 50 else fraction, abs=1e-14)
        assert grid[0, 0] == pytest.approx(1 - fraction, abs=1e-14)
    assert quadratic_mask_field(entry(small), stability_ramp=ramp)[0, -1] == 1.0


@pytest.mark.parametrize("invalid", [True, 0, -1, 64, 3.5, "5", None])
def test_invalid_width(invalid):
    with pytest.raises(ValueError):
        W2(n_bits=invalid)
    ad = W1()
    with pytest.raises(ValueError):
        ad.n_bits = invalid
    assert ad.n_bits == 5


def test_ramp_change_refreshes_index_and_cached_prefixes(corner):
    source = {"k": entry(corner, stability=[0.95])}
    sender = W2(source)
    assert sender.embed("00000") == (["k"], 5, 0)
    stale = sender.build_index()
    sender.stability_ramp = False
    with pytest.raises(ValueError):
        sender.build_prefix_maps(stale)
    assert sender.embed("00000") == ([], -1, -1)
    assert sender.build_index() == {"11111": ["k"]}
    assert W1().extract(sender.embed("11111"), source=source) == "11111"


@pytest.mark.parametrize("adapter", [W1, W2])
def test_width_change_refreshes_index_and_cached_prefixes(adapter, corner):
    source = {"k": entry(corner)}
    sender = adapter(source)
    assert sender.embed("11111") == (["k"], 5, 0)
    sender.n_bits = 3
    assert sender.build_index() == {"111": ["k"]}
    payload = sender.embed("11111")
    assert payload == (["k"] * 5, 1, 0)
    assert adapter(n_bits=3).extract(payload, source=source) == "11111"
    for n_bits in (1, 63):
        sender.n_bits = n_bits
        assert len(next(iter(sender.build_index()))) == n_bits


@pytest.mark.parametrize("adapter", [W1, W2])
def test_old_index_owns_margins_and_preserves_ties(adapter, corner):
    good, poor = entry(corner), entry(corner, iou=[0.90])
    sender = adapter({"weak": poor, "z": good, "a": good})
    first = sender.build_index()
    # Overlapping keys must retain their old scores, disjoint keys must still work.
    second = sender.build_index({"weak": good, "z": poor, "other": good})
    for index, order in [(first, ["z", "a", "weak"]), (second, ["weak", "other", "z"])]:
        prefixes = sender.build_prefix_maps(index)
        for width in range(1, 6):
            assert prefixes[width]["1" * width] == order


@pytest.mark.parametrize("adapter", [W1, W2])
def test_rank_depends_on_worst_margin_within_prefix(adapter, corner):
    # One field is shifted vertically, the other horizontally. The latter
    # has a smaller first coefficient but a larger minimum over all five.
    sender = adapter({"down": entry(np.roll(corner, 2, axis=0)), "right": entry(np.roll(corner, 2, axis=1))})
    assert sender.embed("1", max_window_size=1) == (["down"], 1, 0)
    assert sender.embed("11111") == (["right"], 5, 0)


def test_prefix_ties_keep_full_hash_bucket_traversal_order(corner):
    # IoU below the safe threshold zeros all margins. The two top-left masks
    # therefore stay together when the full-hash buckets merge at width 1.
    top = entry(corner, iou=[0.90])
    bottom = entry(np.flipud(corner), iou=[0.90])
    sender = W1({"z": top, "b": bottom, "a": top})
    index = sender.build_index()
    assert len(index) == 2
    assert sender.build_prefix_maps(index)[1]["1"] == ["z", "a", "b"]


@pytest.mark.parametrize("adapter", [W1, W2])
def test_fallback_padding_and_independent_receiver(adapter, corner):
    source = {"one": entry(corner), "zero": {}}
    sender = adapter(source)
    payload = sender.embed("11100")
    assert payload == (["one", "zero"], 3, 1)
    assert adapter().extract(payload, source=source) == "11100"
    assert sender.embed("11100", max_window_size=1) == (["one"] * 3 + ["zero"] * 2, 1, 0)


def test_historical_ramp_regression_and_source_formats():
    path = Path(__file__).resolve().parents[1] / "dataset/fresh/SAM_test_a_noise.h5"
    if not path.is_file():
        pytest.skip("Optional historical TEST-A noise export unavailable")
    key = "000000000285"
    with h5py.File(path, "r") as f:
        lazy = {key: H5Entry(f[key], key)}
        sender = W2(lazy)
        assert sender.build_index() == {"01101": [key]}
        sender.stability_ramp = False
        assert sender.embed("01101") == ([], -1, -1)
        payload = sender.embed("10010" * 2)
        assert payload == ([key, key], 5, 0)
        for source in (path, str(path), f, lazy, {key: dict(lazy[key])}):
            assert W1().extract(payload, source=source) == "10010" * 2
            assert W2().extract(payload, source=source) == "01101" * 2
