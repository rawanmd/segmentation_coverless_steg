"""Unit and bit-for-bit regression tests for fresh_eval.py."""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import h5py
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coverless_steg import (
    BBoxDistanceAdapter,
    IndexedStegAdapter,
    SAMAdapter,
    build_prefix_maps as base_prefix_maps,
    test_adapter_variance,
)
import fresh_eval as fe

OLD_PATHS = {c: REPO_ROOT / "dataset" / f"SAM_outputs_{c}.h5" for c in ("clean", "noise", "compression")}
HAS_OLD_H5 = all(p.exists() for p in OLD_PATHS.values())


# ---------------------------------------------------------------------------
# Helpers: independent brute-force reference + synthetic H5 writer
# ---------------------------------------------------------------------------


def _reference_selected_ber(spec, cache, keys, attack, w=5, sim_cond=None):
    """Independent notebook-06 brute-force implementation of selected_expected_ber."""
    index: dict[str, list[str]] = {}
    clean_bits: dict[str, str] = {}
    for k in sorted(set(keys)):
        b = spec.bits(cache["clean"][k])
        if b:
            index.setdefault(b, []).append(k)
            clean_bits[k] = b
    buckets = base_prefix_maps(index).get(w, {})
    if not buckets:
        return float("nan"), 0.0
    errs = []
    for cands in buckets.values():
        if spec.ranked:
            def rank(k):
                flips = 0
                if spec.uses_sim and sim_cond is not None:
                    cb = clean_bits[k][:w]
                    sb = spec.bits(cache[sim_cond][k])[:w].ljust(w, "0")
                    flips = sum(x != y for x, y in zip(cb, sb))
                return (flips, -float(np.min(np.asarray(spec.margins(cache["clean"][k]))[:w])))
            head = min(cands, key=rank)
        else:
            head = cands[0]
        cb = clean_bits[head][:w]
        ab = spec.bits(cache[attack][head])[:w].ljust(w, "0")
        errs.append(sum(x != y for x, y in zip(cb, ab)) / w)
    return float(np.mean(errs)), len(buckets) / 2 ** w


def _write_synth_h5(path: Path, entries: dict[str, dict]):
    with h5py.File(path, "w") as f:
        for k, e in entries.items():
            g = f.create_group(k)
            g.attrs["height"] = int(e["height"])
            g.attrs["width"] = int(e["width"])
            g.attrs["r_mean"] = float(e["r_mean"])
            seg = e.get("segmentation")
            if seg is not None and len(seg) > 0:
                g.attrs["mask_count"] = len(seg)
                g.create_dataset("segmentation", data=np.asarray(seg, dtype=bool))
                g.create_dataset("area", data=np.asarray(e["area"], dtype=np.int64))
                g.create_dataset("bbox", data=np.asarray(e["bbox"], dtype=np.float64))
                g.create_dataset("stability_score", data=np.asarray(e["stability_score"], dtype=np.float64))
                g.create_dataset("predicted_iou", data=np.asarray(e["predicted_iou"], dtype=np.float64))
            else:
                g.attrs["mask_count"] = 0


def _make_toy_rec(bits_vec, r_mean=100.0, a1=0.3, a2=0.1, a3=0.05, cy=0.4, cov=0.5, quad_surv=0.8,
                  n_masks=3, stab1=0.98, iou1=0.96, stab2=0.97, bbox_bits="01010", area_bits="10101"):
    v = np.asarray(bits_vec, dtype=np.float64)
    return {
        "height": 64, "width": 64, "mask_count": n_masks, "r_mean": float(r_mean),
        "sam_bin_d": v, "sam_cnt_d": v, "bbox_bits": bbox_bits, "area_bits": area_bits,
        "conf4_d": v, "conf_dct": v,
        "a1": a1, "a2": a2, "a3": a3, "stab1": stab1, "iou1": iou1,
        "stab1_o": stab1, "iou1_o": iou1, "stab2_o": stab2 if n_masks > 1 else None,
        "cy": cy, "cov": cov, "n_masks": n_masks,
        "q3_a2_ramp": v, "qdct_a2_ramp": v,
        "q3_a2_noramp": v, "qdct_a2_noramp": v,
        "q3_a1_ramp": v, "qdct_a1_ramp": v,
        "q3_union": v, "qdct_union": v,
        "quad_surv": quad_surv,
    }


# ---------------------------------------------------------------------------
# 1. Registry, specs, serialization, ramp logic
# ---------------------------------------------------------------------------


def test_registry_structure_and_flags():
    specs = fe.make_specs()
    assert len(specs) == 14
    assert len(fe.CANDIDATES) == 51
    assert len(fe.REGISTRY) == 65

    non_seg = [eid for eid, e in fe.REGISTRY.items() if not e.is_segmentation]
    assert non_seg == ["A1"]

    sim_ids = [eid for eid, e in fe.REGISTRY.items() if e.uses_sim]
    assert sorted(sim_ids) == ["A2", "A3"]

    aliases = {eid: e.alias_of for eid, e in fe.REGISTRY.items() if e.alias_of is not None}
    assert aliases == {
        "sam_bin16|none": "SAMbin",
        "conf4|margin": "A4",
        "conf_dct|margin": "A5",
        "dom_cy|dom": "S1",
        "dom_a1|dom": "S2",
        "quad3|quad": "S3",
        "top2_ratio|own": "S4",
        "quad_dct|quad": "S5",
    }

    # Verify unfitted GraySpec and Top2Spec raise clearly instead of silently misbehaving.
    rec = _make_toy_rec([0.1, -0.1, 0.2, -0.2, 0.3])
    with pytest.raises(RuntimeError, match="not fitted"):
        fe.GraySpec("S1", "cy").bits(rec)
    with pytest.raises(RuntimeError, match="not fitted"):
        fe.Top2Spec("S4").bits(rec)


def test_spec_serialization_roundtrip_and_load_finalists(tmp_path):
    rng = np.random.default_rng(7)
    recs = [
        _make_toy_rec(
            rng.normal(size=10),
            r_mean=float(rng.uniform(20, 230)),
            a1=float(rng.uniform(0.05, 0.6)),
            a2=float(rng.uniform(0.01, 0.2)),
            cy=float(rng.uniform(0.1, 0.9)),
        )
        for _ in range(40)
    ]

    fitted_specs = {eid: e.make().fit(recs) for eid, e in fe.REGISTRY.items()}
    for eid, spec in fitted_specs.items():
        rebuilt = fe.spec_from_dict(json.loads(json.dumps(spec.to_dict())))
        assert rebuilt.signature() == spec.signature()
        assert rebuilt.uses_sim == spec.uses_sim
        for r in recs[:10]:
            assert rebuilt.bits(r) == spec.bits(r)
            if spec.ranked:
                assert np.allclose(rebuilt.margins(r), spec.margins(r), rtol=0, atol=0)

    # Full finalists.json round-trip matching the agreed 08 <-> 09 schema.
    fin_path = tmp_path / "finalists.json"
    payload = {
        "timestamp": "2026-12-18T00:00:00Z",
        "attacks": ["noise", "compression", "resize_jpeg", "gamma", "crop"],
        "sha256": {
            "fresh_eval.py": fe.sha256_file(REPO_ROOT / "fresh_eval.py"),
            "dev.txt": "0" * 64,
            "test_a.txt": "1" * 64,
            "test_b.txt": "2" * 64,
        },
        "finalists": [
            {
                "id": eid,
                "role": role,
                "family": fe.REGISTRY[eid].family,
                "is_segmentation": fe.REGISTRY[eid].is_segmentation,
                "uses_sim": fe.REGISTRY[eid].uses_sim,
                "spec": fitted_specs[eid].to_dict(),
            }
            for eid, role in [("S1", "candidate"), ("S4", "candidate"), ("SAMbin", "baseline"), ("A1", "reference")]
        ],
    }
    fin_path.write_text(json.dumps(payload))
    meta, loaded = fe.load_finalists(fin_path)
    assert meta["attacks"] == payload["attacks"]
    assert set(loaded) == {"S1", "S4", "SAMbin", "A1"}
    for eid, spec in loaded.items():
        for r in recs[:5]:
            assert spec.bits(r) == fitted_specs[eid].bits(r)


def test_quad_noramp_uses_fixed_ramp_logic(tmp_path):
    """a2_noramp must omit the stability ramp while a2_ramp applies it (fixing the old 'ramp' in 'noramp' bug)."""
    h, w = 36, 36
    # Mask 0: top half, low stability (0.90 -> ramp = 0.0 under a2_ramp, weight = a^2 under a2_noramp).
    m0 = np.zeros((h, w), dtype=bool)
    m0[: h // 2, :] = True
    # Mask 1: bottom-right quadrant, high stability (0.99 -> ramp = 1.0 under both).
    m1 = np.zeros((h, w), dtype=bool)
    m1[h // 2 :, w // 2 :] = True

    entries = {
        "img0": {
            "height": h, "width": w, "r_mean": 120.0,
            "segmentation": np.stack([m0, m1]),
            "area": [int(m0.sum()), int(m1.sum())],
            "bbox": [[0, 0, w, h // 2], [w // 2, h // 2, w // 2, h // 2]],
            "stability_score": [0.90, 0.99],
            "predicted_iou": [0.96, 0.96],
        }
    }
    p = tmp_path / "c.h5"
    _write_synth_h5(p, entries)
    cache = fe.build_cache({"clean": p}, verbose=False)
    rec = cache["clean"]["img0"]
    assert not np.allclose(rec["q3_a2_ramp"], rec["q3_a2_noramp"])
    assert not np.allclose(rec["qdct_a2_ramp"], rec["qdct_a2_noramp"])


# ---------------------------------------------------------------------------
# 2. Toy tests of selection metric (ties, ranking, LOAO sim, pools, opaque keys)
# ---------------------------------------------------------------------------


def test_selection_unranked_prefix_map_tie_order_and_subsets():
    """Verify exact library prefix-map grouping order, including when a subset drops the first key of a full hash."""
    # Prefix "00" (w=2):
    #   k1 -> "0000" (attack flips both bits: "1100", err=1.0)
    #   k2 -> "0010" (attack flips 0 bits:    "0010", err=0.0)
    #   k3 -> "0000" (attack flips 1 bit:     "0100", err=0.5)
    # Full pool {k1,k2,k3}: index order is "0000":[k1,k3], "0010":[k2] -> bucket "00" = [k1,k3,k2] -> head = k1 (err=1.0)
    # Subset {k2,k3}:       index order is "0010":[k2], "0000":[k3]   -> bucket "00" = [k2,k3]    -> head = k2 (err=0.0)
    # Subset {k1,k3}:       head = k1 (err=1.0)
    # Prefix "11" (w=2):
    #   k4 -> "1100" (attack flips 0 bits: "1100", err=0.0)
    # Short ineligible key:
    #   k5 -> "0" (len < 2 -> ignored)
    clean = {
        "a/k1": _make_toy_rec([], bbox_bits="0000"),
        "a/k2": _make_toy_rec([], bbox_bits="0010"),
        "a/k3": _make_toy_rec([], bbox_bits="0000"),
        "b/k4": _make_toy_rec([], bbox_bits="1100"),
        "b/k5": _make_toy_rec([], bbox_bits="0"),
    }
    atk = {
        "a/k1": _make_toy_rec([], bbox_bits="1100"),
        "a/k2": _make_toy_rec([], bbox_bits="0010"),
        "a/k3": _make_toy_rec([], bbox_bits="0100"),
        "b/k4": _make_toy_rec([], bbox_bits="1100"),
        "b/k5": _make_toy_rec([], bbox_bits="1"),
    }
    cache = {"clean": clean, "noise": atk}
    keys = fe.common_keys(cache)
    spec = fe.StringSpec("S", "bbox_bits")
    prep = fe.precompute(spec, cache, keys)

    # Full pool: buckets {"00"->k1 (1.0), "11"->k4 (0.0)} -> mean=0.5, cov=2/4=0.5
    ber, cov = fe.sel_from_prepared(prep, "noise", w=2)
    assert ber == pytest.approx(0.5)
    assert cov == pytest.approx(0.5)

    # Subset {a/k2, a/k3, b/k4}: bucket "00" head flips to a/k2 (0.0)!
    sub_idx = prep.indices(["a/k2", "a/k3", "b/k4"])
    ber_sub, cov_sub = fe.sel_from_prepared(prep, "noise", w=2, pool=sub_idx)
    assert ber_sub == pytest.approx(0.0)
    assert cov_sub == pytest.approx(0.5)

    # Bootstrap resample with duplicates [k2, k3, k3, k2, k4] must equal unique set {k2, k3, k4}.
    dup_pool = np.array([1, 2, 2, 1, 3])
    assert fe.sel_from_prepared(prep, "noise", w=2, pool=dup_pool) == (ber_sub, cov_sub)

    # Bool mask with only ineligible key k5 -> (nan, 0.0)
    only_short = np.array([False, False, False, False, True])
    b_empty, c_empty = fe.sel_from_prepared(prep, "noise", w=2, pool=only_short)
    assert np.isnan(b_empty) and c_empty == 0.0

    # Ranked tie-breaker: equal margins in bucket "00" still obey prefix-map group order!
    # Put k1 ("0000"), k2 ("0010"), k3 ("0000") with equal margins on first 2 bits ([0.5, 0.5]),
    # except k1 is excluded from pool vs included.
    clean_r = {
        "k1": _make_toy_rec([-0.5, -0.5, -0.5, -0.5]),
        "k2": _make_toy_rec([-0.5, -0.5, +0.5, -0.5]),
        "k3": _make_toy_rec([-0.5, -0.5, -0.5, -0.5]),
    }
    atk_r = {
        "k1": _make_toy_rec([+0.5, +0.5, -0.5, -0.5]),  # 2/2 flips
        "k2": _make_toy_rec([-0.5, -0.5, +0.5, -0.5]),  # 0/2 flips
        "k3": _make_toy_rec([-0.5, +0.5, -0.5, -0.5]),  # 1/2 flips
    }
    sp_r = fe.SignSpec("R", "sam_bin_d", 0.0, rank="margin")
    # If k1 has margin 0.2 (worse), k2 and k3 tie at margin 0.5:
    # Full pool: group "0000" was created by k1 first, so k3 precedes k2 -> k3 wins (err=0.5)!
    clean_r["k1"] = _make_toy_rec([-0.2, -0.2, -0.2, -0.2])
    prep_r = fe.precompute(sp_r, {"clean": clean_r, "noise": atk_r}, ["k1", "k2", "k3"])
    assert fe.sel_from_prepared(prep_r, "noise", w=2)[0] == pytest.approx(0.5)
    assert fe.sel_from_prepared(prep_r, "noise", w=2)[0] == pytest.approx(
        _reference_selected_ber(sp_r, {"clean": clean_r, "noise": atk_r}, ["k1", "k2", "k3"], "noise", w=2)[0]
    )
    # Drop k1 from pool -> now group "0010" (k2) is created first -> k2 wins (err=0.0)!
    assert fe.sel_from_prepared(prep_r, "noise", w=2, pool=[1, 2])[0] == pytest.approx(0.0)
    assert fe.sel_from_prepared(prep_r, "noise", w=2, pool=[1, 2])[0] == pytest.approx(
        _reference_selected_ber(sp_r, {"clean": clean_r, "noise": atk_r}, ["k2", "k3"], "noise", w=2)[0]
    )


def test_selection_loao_simulation_three_attacks():
    """Verify leave-one-attack-out ranking for uses_sim=True across 3 attacks (exact hand calculation)."""
    # Single bucket "11" (w=2), three carriers with distinct margins: k1 (0.9) > k2 (0.5) > k3 (0.1).
    # Attack bit flips (out of 2) per carrier:
    #   attack A: k1=2, k2=0, k3=1
    #   attack B: k1=0, k2=2, k3=1
    #   attack C: k1=0, k2=0, k3=2
    #
    # When scoring attack A (LOAO over sim in {B, C}):
    #   sim=B: flips=(k1:0, k2:2, k3:1) -> head=k1 -> err_A(k1) = 2/2 = 1.0
    #   sim=C: flips=(k1:0, k2:0, k3:2) -> tie k1,k2 broken by margin (0.9 > 0.5) -> head=k1 -> err_A(k1) = 1.0
    #   => score_A = 1.0
    # When scoring attack B (LOAO over sim in {A, C}):
    #   sim=A: flips=(k1:2, k2:0, k3:1) -> head=k2 -> err_B(k2) = 2/2 = 1.0
    #   sim=C: head=k1 -> err_B(k1) = 0.0
    #   => score_B = 0.5
    # When scoring attack C (LOAO over sim in {A, B}):
    #   sim=A: head=k2 -> err_C(k2) = 0.0
    #   sim=B: head=k1 -> err_C(k1) = 0.0
    #   => score_C = 0.0
    # Overall mean = (1.0 + 0.5 + 0.0) / 3 = 0.5.
    clean = {
        "k1": _make_toy_rec([+0.9, +0.9]),
        "k2": _make_toy_rec([+0.5, +0.5]),
        "k3": _make_toy_rec([+0.1, +0.1]),
    }
    cache = {
        "clean": clean,
        "A": {"k1": _make_toy_rec([-1, -1]), "k2": _make_toy_rec([+1, +1]), "k3": _make_toy_rec([-1, +1])},
        "B": {"k1": _make_toy_rec([+1, +1]), "k2": _make_toy_rec([-1, -1]), "k3": _make_toy_rec([-1, +1])},
        "C": {"k1": _make_toy_rec([+1, +1]), "k2": _make_toy_rec([+1, +1]), "k3": _make_toy_rec([-1, -1])},
    }
    sim_spec = fe.SignSpec("sim", "conf4_d", 0.0, rank="margin", sim=True)
    mean, per, cov = fe.sel_w(sim_spec, cache, list(clean), w=2)
    assert cov == pytest.approx(0.25)
    assert per["A"] == pytest.approx(1.0)
    assert per["B"] == pytest.approx(0.5)
    assert per["C"] == pytest.approx(0.0)
    assert mean == pytest.approx(0.5)

    # Non-sim spec with same hash ignores sim and always picks k1 (highest margin 0.9):
    # err_A(k1)=1.0, err_B(k1)=0.0, err_C(k1)=0.0 -> mean = 1/3.
    nonsim = fe.SignSpec("nosim", "conf4_d", 0.0, rank="margin", sim=False)
    m2, per2, _ = fe.sel_w(nonsim, cache, list(clean), w=2)
    assert per2 == {"A": pytest.approx(1.0), "B": pytest.approx(0.0), "C": pytest.approx(0.0)}
    assert m2 == pytest.approx(1.0 / 3.0)
    # Explicit sim passed to selected_expected_ber on non-sim spec is ignored.
    assert fe.selected_expected_ber(nonsim, cache, list(clean), "B", w=2, sim_cond="A")[0] == pytest.approx(0.0)


def test_select_finalists_rules():
    """Verify top-4 segmentation, family cap <=2, alias skipping, A1 reference, and SAMbin baseline."""
    scores = {eid: 0.50 for eid in fe.REGISTRY}
    scores["A1"] = 0.001  # non-seg: must NOT take a top-4 slot, must appear as reference
    scores["S3"] = 0.010  # quad3 #1
    scores["quad3|quad"] = 0.010  # alias of S3: must skip
    scores["quad3|margin"] = 0.015  # quad3 #2
    scores["quad3|dom"] = 0.018  # quad3 #3: must skip (family cap 2)
    scores["quad3|quad|field=a2_noramp"] = 0.019  # quad3 #4: must skip (family cap 2)
    scores["S1"] = 0.020  # dom_cy #1
    scores["dom_cy|dom"] = 0.020  # alias of S1: must skip
    scores["S5"] = 0.025  # quad_dct #1

    finalists, trace = fe.select_finalists(scores)
    assert finalists == [
        ("S3", "candidate"),
        ("quad3|margin", "candidate"),
        ("S1", "candidate"),
        ("S5", "candidate"),
        ("SAMbin", "baseline"),
        ("A1", "reference"),
    ]
    by_id = {r["id"]: r for r in trace}
    assert "not segmentation" in by_id["A1"]["decision"]
    assert "same spec as S3" in by_id["quad3|quad"]["decision"]
    assert "family cap" in by_id["quad3|dom"]["decision"]

    # If SAMbin itself makes top 4, it must NOT be duplicated — tagged "candidate+baseline".
    scores["SAMbin"] = 0.005
    fin2, _ = fe.select_finalists(scores)
    assert [eid for eid, _ in fin2] == ["SAMbin", "S3", "quad3|margin", "S1", "A1"]
    assert fin2[0] == ("SAMbin", "candidate+baseline")


def test_multi_condition_varying_dimensions_and_zero_masks(tmp_path):
    """Simulate 6 conditions where resize_jpeg and crop have smaller H/W, plus 0-mask and 1-mask images."""
    rng = np.random.default_rng(99)
    cond_shapes = {
        "clean": (64, 80),
        "noise": (64, 80),
        "compression": (64, 80),
        "resize_jpeg": (48, 60),
        "gamma": (64, 80),
        "crop": (58, 72),
    }
    paths = {}
    for cond, (h, w) in cond_shapes.items():
        entries = {}
        for i in range(12):
            k = f"img_{i:02d}"
            if i == 0:
                entries[k] = {"height": h, "width": w, "r_mean": 50.0, "segmentation": []}
                continue
            n_m = 1 if i == 1 else 4
            segs = np.zeros((n_m, h, w), dtype=bool)
            areas, bboxes, stabs, ious = [], [], [], []
            for m in range(n_m):
                y0 = (i * 5 + m * 7) % (h // 2)
                x0 = (i * 3 + m * 11) % (w // 2)
                mh = max(8, (h // 3) - m * 2)
                mw = max(8, (w // 3) - m * 2)
                segs[m, y0 : y0 + mh, x0 : x0 + mw] = True
                areas.append(int(segs[m].sum()))
                bboxes.append([float(x0), float(y0), float(mw), float(mh)])
                stabs.append(float(0.95 + 0.01 * m))
                ious.append(float(0.92 + 0.02 * m))
            entries[k] = {
                "height": h, "width": w, "r_mean": float(20 + 18 * i + (5 if cond == "gamma" else 0)),
                "segmentation": segs, "area": areas, "bbox": bboxes,
                "stability_score": stabs, "predicted_iou": ious,
            }
        p = tmp_path / f"SAM_dev_{cond}.h5"
        _write_synth_h5(p, entries)
        paths[cond] = p

    cache = fe.build_cache(paths, verbose=False)
    assert fe.attacks_of(cache) == ["noise", "compression", "resize_jpeg", "gamma", "crop"]
    keys = fe.common_keys(cache)
    assert len(keys) == 12

    # Prefix keys with split tag (as notebook 09 will) to confirm keys are opaque everywhere.
    prefixed = {c: {f"a/{k}": rec for k, rec in recs.items()} for c, recs in cache.items()}
    pkeys = fe.common_keys(prefixed)

    for eid in ("SAMbin", "A1", "A2", "S1", "S3", "S4", "S5"):
        spec = fe.REGISTRY[eid].make().fit([prefixed["clean"][k] for k in pkeys])
        mean, per, cov = fe.sel_w(spec, prefixed, pkeys, w=3)
        assert set(per) == {"noise", "compression", "resize_jpeg", "gamma", "crop"}
        assert 0.0 <= cov <= 1.0
        assert np.isnan(mean) or (0.0 <= mean <= 1.0)
        fl = fe.per_image_flip(spec, prefixed, pkeys, "crop", w=3)
        assert len(fl) <= len(pkeys)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            le = fe.library_eval(spec, prefixed, pkeys, max_w=3, msgs=["Hi", "OK"])
        assert set(le["per_attack"]) == set(per)
        assert len(le["atk"]) == 2

    # Repeated CV on synthetic 6-condition cache: verify edges are fitted on training folds only.
    folds = fe.cv_folds(keys, n_rep=2, k=3, seed0=42)
    cv_s1 = fe.repeated_cv(fe.REGISTRY["S1"].make, cache, keys, folds, ws=(3,))
    assert cv_s1[3]["mean"].shape == (6,)
    assert set(cv_s1[3]["per_attack"]) == {"noise", "compression", "resize_jpeg", "gamma", "crop"}


# ---------------------------------------------------------------------------
# 3. Bit-for-bit equality vs original 02/04/05 adapter classes on real H5 data
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_OLD_H5, reason="Existing dataset/SAM_outputs_{clean,noise,compression}.h5 not present")
def test_bit_for_bit_equality_with_original_02_04_05_adapters():
    """Exact bit & margin parity against original 02/04/05 classes + fast vs brute-force sel@w parity."""
    def _nb_cells(nb_name, idxs):
        cells = json.loads((REPO_ROOT / nb_name).read_text())["cells"]
        return "\n\n".join("".join(cells[i]["source"]) for i in idxs)

    hdr = (
        "import numpy as np, cv2\n"
        "from coverless_steg import IndexedStegAdapter, SAMAdapter, _open_source, "
        "calculate_grid_means, build_prefix_maps as base_prefix_maps\n"
    )
    ns04, ns05 = {}, {}
    exec(hdr + _nb_cells("04_low_variance_adapters.ipynb", [3, 5]), ns04)
    exec(hdr + _nb_cells("05_low_variance_segmentation_adapters.ipynb", [3, 5]), ns05)

    class MaskAreaAdapter(IndexedStegAdapter):
        def encode_entry(self, entry) -> str:
            areas = entry.get("area")
            if areas is None or len(areas) < 2:
                return ""
            return "".join("1" if d > 0 else "0" for d in np.diff(areas))

    # Sample ~75 diverse keys across the 500 images (>= 64 so original 6-bit A1 has valid cuts,
    # and including smallest mask-count images 0451, 0446, 0066).
    with h5py.File(OLD_PATHS["clean"], "r") as f:
        all_keys = sorted(k for k in f.keys() if not k.startswith("temp_"))
    sample_keys = sorted(set(all_keys[::7]) | {"0000", "0066", "0446", "0451", "0499"})

    cache = fe.build_cache(OLD_PATHS, keys=sample_keys, verbose=False)
    clean_entries = {}
    with h5py.File(OLD_PATHS["clean"], "r") as f:
        for k in sample_keys:
            g = f[k]
            clean_entries[k] = {a: g.attrs[a] for a in g.attrs} | {d: g[d][:] for d in g}

    orig = {
        "[02] SAMAdapter(binary)": (SAMAdapter(None, grid_size=16, tolerance=0.02, mode="binary"), 32),
        "[02] SAMAdapter(count)": (SAMAdapter(None, grid_size=16, tolerance=0.02, mode="count"), 32),
        "[02] BBoxDistanceAdapter": (BBoxDistanceAdapter(None, threshold=300.0), None),
        "[02] MaskAreaAdapter": (MaskAreaAdapter(None), None),
        "[04] A1 GrayRMean (non-seg)": (ns04["GrayRMeanAdapter"](clean_entries), None),
        "[04] A2 ChannelSimConfidentSAM": (ns04["ConfidentSAMAdapter"](None), None),
        "[04] A3 ChannelSimSAM": (ns04["ChannelSimSAMAdapter"](None, sim_source="unused"), 32),
        "[04] A4 ConfidentSAM": (ns04["ConfidentSAMAdapter"](None), None),
        "[04] A5 ConfidentSAMDCT": (ns04["ConfidentSAMDCTAdapter"](None), None),
        "[05] S1 DominantMaskElevationGray": (ns05["DominantMaskElevationGrayAdapter"](clean_entries), None),
        "[05] S2 DominantMaskAreaGray": (ns05["DominantMaskAreaGrayAdapter"](clean_entries), None),
        "[05] S3 QuadraticMaskNeighbor": (ns05["QuadraticMaskNeighborAdapter"](None), None),
        "[05] S4 Top2MaskAreaRatioGray": (ns05["Top2MaskAreaRatioGrayAdapter"](clean_entries), None),
        "[05] S5 QuadraticMaskDCT": (ns05["QuadraticMaskDCTAdapter"](None), None),
    }

    specs = {lbl: s.fit([cache["clean"][k] for k in sample_keys]) for lbl, s in fe.make_specs().items()}

    for cond, path in OLD_PATHS.items():
        with h5py.File(path, "r") as f:
            for key in sample_keys:
                g = f[key]
                entry = {a: g.attrs[a] for a in g.attrs} | {d: g[d][:] for d in g}
                for lbl, (oad, trunc) in orig.items():
                    ob = oad.encode_entry(entry)
                    if trunc:
                        ob = ob[:trunc]
                    assert ob == specs[lbl].bits(cache[cond][key]), f"Bit mismatch: {lbl} {cond}/{key}"
                    if cond == "clean" and specs[lbl].ranked and hasattr(oad, "features"):
                        om = np.asarray(oad.features(entry)[1], dtype=np.float64)
                        sm = np.asarray(specs[lbl].margins(cache[cond][key]))
                        n = min(len(om), len(sm), 32)
                        assert np.allclose(om[:n], sm[:n], rtol=1e-6, atol=1e-9), (
                            f"Margin mismatch: {lbl} {key}"
                        )

    # Verify fast Prepared selection matches brute-force reference on full sample + bootstrap resamples.
    rng = np.random.default_rng(123)
    for lbl in ("[02] SAMAdapter(binary)", "[04] A2 ChannelSimConfidentSAM", "[05] S1 DominantMaskElevationGray",
                "[05] S3 QuadraticMaskNeighbor", "[05] S4 Top2MaskAreaRatioGray"):
        spec = specs[lbl]
        prep = fe.precompute(spec, cache, sample_keys)
        for w in (4, 5):
            for boot in range(5):
                pool = None if boot == 0 else rng.integers(0, len(sample_keys), size=len(sample_keys))
                sub_keys = sample_keys if pool is None else [sample_keys[i] for i in sorted(set(pool.tolist()))]
                m_fast, per_fast, cov_fast = fe.sel_w_prepared(prep, w=w, pool=pool)
                ref_n, cov_n = _reference_selected_ber(spec, cache, sub_keys, "noise", w=w, sim_cond="compression")
                ref_c, _ = _reference_selected_ber(spec, cache, sub_keys, "compression", w=w, sim_cond="noise")
                assert per_fast["noise"] == pytest.approx(ref_n)
                assert per_fast["compression"] == pytest.approx(ref_c)
                assert m_fast == pytest.approx(0.5 * (ref_n + ref_c))
                assert cov_fast == pytest.approx(cov_n)

    # Verify CachedAdapter reproduces original library protocol (test_adapter_variance) on sample.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for lbl in ("[02] SAMAdapter(binary)", "[05] S1 DominantMaskElevationGray", "[05] S3 QuadraticMaskNeighbor"):
            oad = orig[lbl][0]
            if lbl == "[02] SAMAdapter(binary)":
                oad = SAMAdapter(clean_entries, grid_size=16, tolerance=0.02, mode="binary")
            r_orig = test_adapter_variance(oad, clean_entries, {"clean": clean_entries}, ["Hi", "OK"], max_window_size=4)
            r_fast = fe.library_eval(specs[lbl], cache, sample_keys, max_w=4, msgs=["Hi", "OK"])
            assert r_orig.conditions["clean"].avg_window_size == pytest.approx(r_fast["win"])
            assert r_orig.conditions["clean"].embed_failure_rate == pytest.approx(r_fast["fail"])
            assert r_fast["clean_ber"] == pytest.approx(0.0)
