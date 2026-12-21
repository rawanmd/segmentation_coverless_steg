import numpy as np
import pytest

import fresh_eval as fe
from validation.protocol import ATTACKS, CHUNKS, score_pool


def fixture(bits):
    return {c: {k: {"signs": np.array([1 if b == "1" else -1 for b in k])}
                for k in bits} for c in fe.CONDITIONS}


SPEC = fe.SignSpec("toy", "signs", 0, n=5)


def test_full_coverage_and_attack_weighting():
    cache = fixture(CHUNKS)
    cache["noise"]["11111"]["signs"] *= -1
    out = score_pool(SPEC, cache, CHUNKS)
    assert out["coverage"] == 1
    assert out["chunks"]["bits_per_carrier"] == 5
    assert out["chunks"]["per_attack_errors"] == {a: 5 if a == "noise" else 0 for a in ATTACKS}
    assert out["sel5"] == out["chunks"]["ber"] == 5/800
    assert out["messages"]["requests"] == 45


def test_missing_buckets_count_failures_and_padding():
    cache = fixture(["00000"])
    out = score_pool(SPEC, cache, ["00000"])
    assert out["sel5"] == 0
    assert out["chunks"]["failures"] == 31
    assert out["chunks"]["ber"] == 31/32
    assert out["messages"]["bits_per_carrier"] is None
    assert out["messages"]["ber"] == 1
    cache = fixture(["00000", "11111"])
    out = score_pool(SPEC, cache, ["00000", "11111"])
    chunks = out["chunks"]
    assert chunks["failures"] == chunks["ber"] == 0
    assert chunks["fallback"] == 30
    assert chunks["bits_per_carrier"] == 160 / chunks["transmissions"] < 5
    assert chunks["distinct_carriers"] == 2
    assert chunks["widths"][3] > 0


def test_pool_identity_and_incomplete_inputs():
    cache = fixture(CHUNKS)
    with pytest.raises(ValueError):
        score_pool(SPEC, cache, ["00000"] * 2)
    del cache["crop"]["00000"]
    with pytest.raises(KeyError):
        score_pool(SPEC, cache, CHUNKS)


def test_all_frozen_methods_against_historical_library_on_synthetic_records():
    # Includes SAMbin's longer hashes and A1's fitted six-bit Gray quantizer.
    _, methods = fe.load_finalists()
    rng = np.random.default_rng(412)
    keys = [f"k{i}" for i in range(64)]
    cache = {c: {k: dict(sam_bin_d=rng.standard_normal(32), qdct_a2_noramp=rng.standard_normal(8),
                         qdct_a2_ramp=rng.standard_normal(8), quad_surv=rng.random(),
                         cy=rng.random(), r_mean=rng.uniform(0, 255), a1=.6, a2=.3,
                         n_masks=2, stab1=.99, iou1=.99, cov=.83)
                 for k in keys} for c in fe.CONDITIONS}
    for spec in methods.values():
        result = score_pool(spec, cache, reversed(keys))
        ref = fe.library_eval(spec, cache, keys, 5, fe.MESSAGES + fe.MESSAGES_40)
        assert result["messages"]["ber"] == pytest.approx(ref["atk"].mean(), abs=1e-15)
        assert result["messages"]["mean_within_attack_variance"] == pytest.approx(ref["atk_var"], abs=1e-15)
        mean, _, coverage = fe.sel_w(spec, cache, keys)
        assert result["sel5"] == pytest.approx(mean, abs=1e-15)
        assert result["coverage"] == coverage
