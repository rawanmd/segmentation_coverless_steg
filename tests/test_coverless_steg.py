"""Unit and HDF5 integration tests for coverless_steg and split notebooks."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import warnings

import cv2
import h5py
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coverless_steg import (
    AdversaryEvalReport,
    BBoxDistanceAdapter,
    CoverlessStegPort,
    DEFAULT_EVAL_MESSAGES,
    DEFAULT_EVAL_WEIGHTS,
    H5Entry,
    IndexedStegAdapter,
    SAMAdapter,
    apply_gaussian_noise,
    apply_jpeg_comp,
    binary_to_string,
    bit_survival,
    build_prefix_maps,
    calculate_grid_means,
    compare_adapters,
    compare_neighbors,
    compute_bit_errors,
    compute_mask_matrices,
    evaluate_adapter,
    format_leaderboard,
    generate_sam_h5,
    string_to_binary,
    test_adapter_variance,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL_H5 = (
    REPO_ROOT / "dataset" / "SAM_outputs_clean.h5"
    if (REPO_ROOT / "dataset" / "SAM_outputs_clean.h5").exists()
    else REPO_ROOT / "dataset" / "SAM_outputs.h5"
)


# ---------------------------------------------------------------------------
# 1. Binary / text & in-memory attack utilities
# ---------------------------------------------------------------------------


def test_binary_string_roundtrip_and_validation():
    for text in ("", "A", "HelloWorld", "SAM Steg 123!"):
        bits = string_to_binary(text)
        assert len(bits) == 8 * len(text)
        assert binary_to_string(bits) == text

    assert binary_to_string("01001000 01101001") == "Hi"

    with pytest.raises(ValueError):
        string_to_binary("emoji 🚀")
    with pytest.raises(ValueError):
        binary_to_string("0102")


def test_in_memory_gaussian_noise_and_jpeg_no_disk_side_effects(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    img = np.zeros((32, 48, 3), dtype=np.uint8)
    img[:, :, 0] = 240  # pure red in RGB
    img[:, :, 1] = 20
    img[:, :, 2] = 10

    # Zero variance returns identical values; seeded noise is deterministic.
    assert np.array_equal(apply_gaussian_noise(img, variance=0.0, rng=7), img)
    n1 = apply_gaussian_noise(img, mean=0.0, variance=0.01, rng=7)
    n2 = apply_gaussian_noise(img, mean=0.0, variance=0.01, rng=7)
    assert n1.shape == img.shape and n1.dtype == np.uint8
    assert np.array_equal(n1, n2)
    assert not np.array_equal(n1, img)

    # JPEG compression preserves RGB channel order (red stays dominant, blue stays low).
    comp = apply_jpeg_comp(img, quality=90)
    assert comp.shape == img.shape and comp.dtype == np.uint8
    assert float(np.mean(comp[:, :, 0])) > 220.0
    assert float(np.mean(comp[:, :, 2])) < 30.0

    # Ensure no temp files were written anywhere in cwd or /test.jpg.
    assert list(tmp_path.iterdir()) == []
    assert not Path("/test.jpg").exists()

    with pytest.raises(ValueError):
        apply_gaussian_noise(img, variance=-0.1)
    with pytest.raises(ValueError):
        apply_jpeg_comp(img, quality=105)


# ---------------------------------------------------------------------------
# 2. Pure CoverlessStegPort & IndexedStegAdapter contracts
# ---------------------------------------------------------------------------


class DictBitsAdapter(IndexedStegAdapter):
    """Minimal 4-line indexed adapter for deterministic lookup testing."""

    def encode_entry(self, entry) -> str:
        return str(entry.get("bits", ""))


def test_pure_coverless_steg_port_contract_and_variance():
    # Pure port defines ONLY embed and extract (zero mask/index/H5 assumptions).
    assert CoverlessStegPort.__abstractmethods__ == frozenset({"embed", "extract"})
    for leaked_attr in ("encode_entry", "build_index", "build_prefix_maps", "mask_generator"):
        assert not hasattr(CoverlessStegPort, leaked_attr)
    assert issubclass(IndexedStegAdapter, CoverlessStegPort)
    assert issubclass(SAMAdapter, IndexedStegAdapter)
    assert issubclass(BBoxDistanceAdapter, IndexedStegAdapter)

    with pytest.raises(TypeError):
        class IncompleteAdapter(CoverlessStegPort):
            def embed(self, binary_msg: str):
                return binary_msg

        IncompleteAdapter()  # type: ignore[abstract]

    # Pure CoverlessStegPort #1: list-of-keys payload (zero H5, zero masks, zero build_index)
    class NibbleListPortAdapter(CoverlessStegPort):
        def __init__(self, table: dict[str, str]):
            self.table = table

        def embed(self, binary_msg: str) -> list[str] | None:
            if binary_msg == "":
                return []
            inv = {bits: cid for cid, bits in self.table.items()}
            out: list[str] = []
            for i in range(0, len(binary_msg), 2):
                cid = inv.get(binary_msg[i : i + 2])
                if cid is None:
                    return []
                out.append(cid)
            return out

        def extract(self, payload: list[str], source=None) -> str:
            src = self.table if source is None else source
            return "".join(src[cid] for cid in payload)

    clean_tbl = {"c0": "00", "c1": "01", "c2": "10"}  # '11' intentionally absent to test embed failure
    noisy_tbl = {"c0": "00", "c1": "11", "c2": "10"}  # c1 flips 1 bit under perturbation
    pure_list = NibbleListPortAdapter(clean_tbl)
    assert isinstance(pure_list, CoverlessStegPort)
    assert not isinstance(pure_list, IndexedStegAdapter)

    list_report = test_adapter_variance(
        pure_list,
        extraction_sources={"clean": clean_tbl, "noisy": noisy_tbl},
        messages=["", "0110", "1000", "1111"],
        is_binary=True,
    )
    assert list_report.index_keys == 0
    assert list_report.embed_failure_rate == pytest.approx(0.25)  # only '1111' fails
    clean_msgs = list_report.conditions["clean"].messages
    assert [m.embed_succeeded for m in clean_msgs] == [True, True, True, False]
    assert [m.exact_match for m in clean_msgs] == [True, True, True, False]
    assert clean_msgs[0].images_used == 0 and clean_msgs[0].ber == 0.0
    assert clean_msgs[1].images_used == 2 and clean_msgs[1].window_size == 2
    assert clean_msgs[3].ber == pytest.approx(1.0)

    noisy_msgs = list_report.conditions["noisy"].messages
    # "" -> 0.0, "0110" -> "1110" (1/4=0.25), "1000" -> "1000" (0.0), "1111" -> failed (1.0)
    assert [m.ber for m in noisy_msgs] == pytest.approx([0.0, 0.25, 0.0, 1.0])
    assert list_report.conditions["noisy"].mean_ber == pytest.approx(0.3125)

    # Pure CoverlessStegPort #2: non-tuple dict payload
    class DictPayloadPortAdapter(CoverlessStegPort):
        def __init__(self, carriers: dict[str, np.ndarray]):
            self.carriers = carriers

        def embed(self, binary_msg: str) -> dict[str, object] | None:
            if len(binary_msg) > len(self.carriers):
                return None
            chosen: list[str] = []
            inv_flags: list[bool] = []
            for key, bit in zip(sorted(self.carriers), binary_msg):
                parity = "1" if float(np.mean(self.carriers[key])) >= 128.0 else "0"
                chosen.append(key)
                inv_flags.append(parity != bit)
            return {"keys": chosen, "invert": inv_flags}

        def extract(self, payload: dict[str, object], source=None) -> str:
            src = self.carriers if source is None else source
            bits: list[str] = []
            for key, inv in zip(payload["keys"], payload["invert"]):  # type: ignore[index]
                b = float(np.mean(src[key])) >= 128.0
                bits.append("1" if (not b if inv else b) else "0")
            return "".join(bits)

    c_imgs = {f"p{i}": np.full((4, 4), 40 * i, dtype=np.uint8) for i in range(6)}
    n_imgs = dict(c_imgs)
    n_imgs["p0"] = np.full((4, 4), 200, dtype=np.uint8)  # flip p0 across 128 threshold
    dict_port = DictPayloadPortAdapter(c_imgs)
    dict_report = test_adapter_variance(
        dict_port,
        c_imgs,
        {"clean": c_imgs, "perturbed": n_imgs},
        messages=["", "1010", "10101010"],  # len 8 > 6 carriers -> None failure
        is_binary=True,
    )
    assert dict_report.embed_failure_rate == pytest.approx(1 / 3)
    assert dict_report.conditions["clean"].messages[1].exact_match is True
    assert dict_report.conditions["clean"].messages[1].images_used == 1
    assert dict_report.conditions["perturbed"].messages[1].hamming_distance == 1


def test_embed_extract_roundtrip_and_trailing_zeros():
    clean = {
        "k0": {"bits": "101000"},
        "k1": {"bits": "110100"},
        "k2": {"bits": "001100"},
        "k3": {"bits": "011000"},
    }
    adapter = DictBitsAdapter(clean)

    # Case 1: num_zeros == 0 (both positional args and 3-tuple payload supported in extract)
    msg_exact = "10101101"
    payload = adapter.embed(msg_exact, max_window_size=4)
    keys, win, pad = payload
    assert keys == ["k0", "k1"]
    assert win == 4 and pad == 0
    assert adapter.extract(keys, win, pad) == msg_exact
    assert adapter.extract(payload) == msg_exact
    assert adapter.extract(payload, source=clean) == msg_exact

    # Case 2: num_zeros > 0 AND in-place dict mutation invalidates cached _prefix_maps on same adapter!
    clean["k4"] = {"bits": "010000"}
    msg_five = "110101"  # len=6 -> w=4: chunk0='1101' (k1), chunk1='01' -> '0100' (k4), pad=2!
    payload2 = adapter.embed(msg_five, max_window_size=4)
    keys2, win2, pad2 = payload2
    assert keys2 == ["k1", "k4"]
    assert win2 == 4 and pad2 == 2
    assert adapter.extract(keys2, win2, pad2) == msg_five
    assert adapter.extract(payload2) == msg_five

    # Toggling adapter config attributes also invalidates cached _prefix_maps
    bbox_src = {"b0": {"bbox": [[0, 0, 10, 10], [200, 0, 10, 10]]}}
    bbox_ad = BBoxDistanceAdapter(bbox_src, threshold=300.0)
    assert bbox_ad.embed("0") == (["b0"], 1, 0)
    assert bbox_ad.embed("1") == ([], -1, -1)
    bbox_ad.threshold = 100.0  # distance 200 > 100 -> now encodes '1'
    assert bbox_ad.embed("1") == (["b0"], 1, 0)

    # Empty message and unmatchable message edge cases (both positional and 3-tuple)
    empty_payload = adapter.embed("")
    assert empty_payload == ([], 0, 0)
    assert adapter.extract([], 0, 0) == ""
    assert adapter.extract(empty_payload) == ""

    no_match_adapter = DictBitsAdapter({"only_zeros": {"bits": "0000"}})
    failed = no_match_adapter.embed("1111")
    assert failed == ([], -1, -1)
    assert no_match_adapter.extract(*failed) == ""
    assert no_match_adapter.extract(failed) == ""

    with pytest.raises(TypeError):
        adapter.extract(["k0"])  # missing window_size when not a 3-tuple
    with pytest.raises(ValueError):
        adapter.embed("10a1")


def test_short_extracted_chunk_warns_and_preserves_alignment():
    clean = {"a": {"bits": "1111"}, "b": {"bits": "1100"}}
    # Simulate an attack that drops masks on 'a' (1 bit instead of 4) and 'b' (2 bits instead of 4).
    attacked = {"a": {"bits": "1"}, "b": {"bits": "11"}}
    adapter = DictBitsAdapter(clean)

    msg = "111111"  # w=4, pad=2: 'a' ('1111') + 'b' ('11' padded to '1100')
    keys, win, pad = adapter.embed(msg, max_window_size=4)
    assert (keys, win, pad) == (["a", "b"], 4, 2)

    with pytest.warns(RuntimeWarning, match="right-padding"):
        ext = adapter.extract(keys, win, pad, source=attacked)

    # 'a' padded -> '1000', 'b' padded -> '1100', strip pad=2 -> '100011' (chunk 'b' stays aligned!).
    assert ext == "100011"
    assert len(ext) == len(msg)


def test_legacy_json_index_compatibility():
    legacy_index = {"1011": [{"image path": "img_a.jpg", "pix": 100}]}
    pmaps = build_prefix_maps(legacy_index)
    adapter = DictBitsAdapter({"img_a.jpg": {"bits": "1011"}})
    keys, win, pad = adapter.embed("101", prefix_maps=pmaps)
    assert keys == ["img_a.jpg"] and win == 3 and pad == 0


# ---------------------------------------------------------------------------
# 3. Grid helpers, SAMAdapter, BBoxDistanceAdapter, and generate_sam_h5
# ---------------------------------------------------------------------------


def test_grid_helpers_match_reference_loop_and_zero_masks():
    rng = np.random.default_rng(123)
    seg = rng.random((7, 37, 53)) > 0.7  # non-divisible H=37, W=53
    count_mat, bin_mat = compute_mask_matrices(seg, 37, 53)

    grid_size = 8
    ref = np.zeros((grid_size, grid_size), dtype=np.float64)
    for r in range(grid_size):
        for c in range(grid_size):
            y1, y2 = r * 37 // grid_size, (r + 1) * 37 // grid_size
            x1, x2 = c * 53 // grid_size, (c + 1) * 53 // grid_size
            ref[r, c] = np.mean(count_mat[y1:y2, x1:x2])

    vec = calculate_grid_means(count_mat, grid_size=grid_size)
    assert np.allclose(vec, ref, atol=1e-12)
    bits = compare_neighbors(vec, tolerance=0.02)
    assert len(bits) == 2 * grid_size * (grid_size - 1)

    # Zero-mask entry handling in SAMAdapter & BBoxDistanceAdapter
    sam_count = SAMAdapter({"empty": {"mask_count": 0, "height": 32, "width": 32}}, grid_size=4, mode="count")
    sam_bin = SAMAdapter({"empty": {"mask_count": 0, "height": 32, "width": 32}}, grid_size=4, mode="binary")
    assert sam_count.encode_entry({"mask_count": 0}) == "0" * 24
    assert sam_bin.encode_entry({"mask_count": 0}) == "0" * 24
    assert BBoxDistanceAdapter().encode_entry({"bbox": [[10, 20, 5, 5]]}) == ""


def test_generate_sam_h5_and_raw_image_fallback(tmp_path):
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    for i in range(3):
        arr = np.full((32, 48, 3), 50 * (i + 1), dtype=np.uint8)
        cv2.imwrite(str(img_dir / f"{i:04d}.jpg"), arr)

    class DummyMaskGen:
        def generate(self, image_rgb: np.ndarray):
            h, w = image_rgb.shape[:2]
            m1 = np.zeros((h, w), dtype=bool)
            m1[: h // 2, : w // 2] = True
            m2 = np.zeros((h, w), dtype=bool)
            m2[h // 2 :, w // 2 :] = True
            val = int(image_rgb[0, 0, 0])
            return [
                {"segmentation": m1, "bbox": np.array([0, 0, 10, 10]), "area": np.int64(100 + val)},
                {"segmentation": m2, "bbox": np.array([val * 3, 0, 10, 10]), "area": np.int64(200)},
            ]

    mg = DummyMaskGen()
    h5_dir = tmp_path / "out_h5"
    h5_dir.mkdir()
    # Passing directory auto-names SAM_outputs_noise.h5 with zero whitespace
    out_path = generate_sam_h5(h5_dir, img_dir, mg, with_noise=True, num_images=3)
    assert out_path.name == "SAM_outputs_noise.h5"
    assert " " not in out_path.name

    with h5py.File(out_path, "a") as f:
        assert sorted(f.keys()) == ["0000", "0001", "0002"]
        e0 = H5Entry(f["0000"], "0000")
        assert e0["height"] == 32 and e0["width"] == 48 and e0["mask_count"] == 2
        assert f["0000"].attrs["filename"] == "0000.jpg"
        assert "r_mean" in e0 and e0["segmentation"].shape == (2, 32, 48)
        f.create_group("temp_9999")

        # Reject "/", "temp_*", and dataset paths like "0000/bbox" with KeyError
        h5_ad = SAMAdapter(f, grid_size=4)
        for bad_key in ("/", "temp_9999", "0000/bbox"):
            with pytest.raises(KeyError):
                h5_ad.extract([bad_key], window_size=4)

    # Empty image directory and unreadable image raise without leaving empty .h5 files behind
    empty_dir = tmp_path / "empty_imgs"
    empty_dir.mkdir()
    missing_out = tmp_path / "never_created.h5"
    with pytest.raises(FileNotFoundError):
        generate_sam_h5(missing_out, empty_dir, mg)
    assert not missing_out.exists()

    bad_jpg = tmp_path / "corrupt.jpg"
    bad_jpg.write_bytes(b"not a valid jpeg")
    corrupt_out = tmp_path / "corrupt_out.h5"
    with pytest.raises(ValueError, match="Could not read image"):
        generate_sam_h5(corrupt_out, [bad_jpg], mg)
    assert not corrupt_out.exists()

    # Positional mask_generator fallback on raw images
    raw_adapter = SAMAdapter(mg, grid_size=4)
    idx = raw_adapter.build_index(img_dir)
    assert len(idx) >= 1


# ---------------------------------------------------------------------------
# 4. Variance Tester math (clean=0, simulated perturbations, length mismatch)
# ---------------------------------------------------------------------------


def test_compute_bit_errors_and_variance_report_math():
    assert compute_bit_errors("", "") == (0, 0.0)
    assert compute_bit_errors("", "10") == (2, 1.0)
    assert compute_bit_errors("1010", "1010") == (0, 0.0)
    # Length mismatch: 1 mismatch in prefix + 2 missing bits = 3 errors -> 3/4 = 0.75
    assert compute_bit_errors("1010", "11") == (3, 0.75)
    # Extracted longer than expected: 0 prefix mismatch + 2 extra bits = 2 errors -> 2/4 = 0.5
    assert compute_bit_errors("1010", "101011") == (2, 0.5)

    clean_src = {"k0": {"bits": "1010"}, "k1": {"bits": "0101"}}
    noisy_src = {"k0": {"bits": "1011"}, "k1": {"bits": "0101"}}  # k0 flips 1 bit, k1 flips 0 bits
    adapter = DictBitsAdapter(clean_src)

    # Message 1 ('1010' -> k0): 1/4 = 0.25 BER on noisy
    # Message 2 ('0101' -> k1): 0/4 = 0.00 BER on noisy
    # Message 3 ('1111' -> unmatchable): embed fails -> BER 1.0 on both
    report = test_adapter_variance(
        adapter,
        clean_src,
        {"clean": clean_src, "noise": noisy_src},
        messages=["1010", "0101"],
        is_binary=True,
    )

    clean_sum = report.conditions["clean"]
    assert clean_sum.mean_ber == 0.0
    assert clean_sum.ber_variance == 0.0
    assert clean_sum.exact_match_rate == 1.0
    assert clean_sum.embed_failure_rate == 0.0

    noise_sum = report.conditions["noise"]
    expected_bers = np.array([0.25, 0.0])
    assert noise_sum.mean_ber == pytest.approx(float(np.mean(expected_bers)))
    assert noise_sum.ber_variance == pytest.approx(float(np.var(expected_bers)))
    assert noise_sum.ber_std == pytest.approx(float(np.std(expected_bers)))
    assert noise_sum.mean_hamming_distance == pytest.approx(0.5)
    assert noise_sum.hamming_variance == pytest.approx(float(np.var([1.0, 0.0])))
    assert noise_sum.exact_match_rate == pytest.approx(0.5)
    assert "noise" in report.format_table()
    assert report.to_dict()["adapter_name"] == "DictBitsAdapter"

    # Unmatchable message ('1111' when all index entries start with '0'): embed_failure_rate == 0.5
    zero_prefix_src = {"z0": {"bits": "0101"}}
    fail_report = test_adapter_variance(
        DictBitsAdapter(zero_prefix_src),
        zero_prefix_src,
        {"clean": zero_prefix_src},
        messages=["0101", "1111"],
        is_binary=True,
    )
    assert fail_report.embed_failure_rate == pytest.approx(0.5)
    fail_clean = fail_report.conditions["clean"]
    assert fail_clean.embed_failure_rate == pytest.approx(0.5)
    assert fail_clean.messages[1].embed_succeeded is False
    assert fail_clean.messages[1].extracted_bin_msg == ""
    assert fail_clean.messages[1].ber == pytest.approx(1.0)
    assert fail_clean.messages[1].exact_match is False


# ---------------------------------------------------------------------------
# 5. Real HDF5 Dataset Integration & Split Notebooks Verification
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not REAL_H5.exists(), reason="Precomputed SAM HDF5 dataset not present")
def test_real_h5_adapters_and_variance():
    sources = {"clean": REAL_H5}
    for name in ("noise", "compression"):
        candidate = REPO_ROOT / "dataset" / f"SAM_outputs_{name}.h5"
        if candidate.exists():
            sources[name] = candidate

    # 1. Fast full-500-image test with BBoxDistanceAdapter
    bbox_adapter = BBoxDistanceAdapter(REAL_H5)
    bbox_report = test_adapter_variance(
        bbox_adapter, REAL_H5, sources, messages=["Hi", "SAM", "1011011"]
    )
    assert bbox_report.index_keys > 0
    assert bbox_report.conditions["clean"].mean_ber == 0.0
    assert bbox_report.conditions["clean"].ber_variance == 0.0
    assert bbox_report.conditions["clean"].exact_match_rate == 1.0

    # 2. SAMAdapter round-trip + lookup by canonical image_path on real H5 subset & full file
    with h5py.File(REAL_H5, "r") as h5:
        image = h5["0000"]
        assert image["segmentation"][:].shape[0] == image.attrs["mask_count"]
        assert image["bbox"][:].shape[0] == image.attrs["mask_count"]
        assert image["area"][:].shape[0] == image.attrs["mask_count"]
        assert image["predicted_iou"][:].shape[0] == image.attrs["mask_count"]
        assert image["stability_score"][:].shape[0] == image.attrs["mask_count"]
        assert image.attrs["filename"] == "000000000034.jpg"
        subset = {k: H5Entry(h5[k], k) for k in sorted(h5.keys())[:40]}
        first_path = str(H5Entry(h5["0000"], "0000")["image_path"])
        sam_adapter = SAMAdapter(subset, grid_size=16, tolerance=0.02, mode="count")
        sam_report = test_adapter_variance(
            sam_adapter, subset, {"clean": subset}, messages=["Hi", "10110"]
        )
        assert sam_report.conditions["clean"].exact_match_rate == 1.0
        assert sam_report.conditions["clean"].ber_variance == 0.0

    # Verify H5 lookup also works via canonical image_path
    h5_sam = SAMAdapter(REAL_H5, grid_size=16)
    seq_by_key = h5_sam.extract(["0000"], window_size=12, num_zeros=0)
    seq_by_path = h5_sam.extract([first_path], window_size=12, num_zeros=0)
    assert seq_by_key == seq_by_path and len(seq_by_key) == 12


def test_split_notebooks_are_valid_and_legacy_notebook_removed():
    assert not (REPO_ROOT / "segmentation_coverless_steg_sam.ipynb").exists()

    expected_notebooks = [
        "01_generate_sam_h5.ipynb",
        "02_adapters_and_variance_test.ipynb",
        "03_visualization.ipynb",
    ]
    for nb_name in expected_notebooks:
        nb_path = REPO_ROOT / nb_name
        assert nb_path.is_file(), f"Missing notebook: {nb_name}"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert len(code_cells) >= 3
        for idx, cell in enumerate(code_cells):
            src = "".join(cell["source"])
            ast.parse(src, filename=f"{nb_name}#cell-{idx}")
            assert "/test.jpg" not in src


# ---------------------------------------------------------------------------
# 6. Adversary Attack Evaluator & Leaderboard
# ---------------------------------------------------------------------------


def test_bit_survival_and_weight_validation():
    assert len(DEFAULT_EVAL_MESSAGES) == 8
    assert bit_survival(0.0) == pytest.approx(1.0)
    assert bit_survival(0.25) == pytest.approx(0.5)
    assert bit_survival(0.5) == pytest.approx(0.0)
    assert bit_survival(0.75) == pytest.approx(0.0)
    assert bit_survival(1.0) == pytest.approx(0.0)
    assert bit_survival(1.5) == pytest.approx(0.0)

    for bad_ber in (-0.01, float("nan"), True):
        with pytest.raises(ValueError):
            bit_survival(bad_ber)  # type: ignore[arg-type]

    dummy = DictBitsAdapter({"k0": {"bits": "00001111"}})
    for bad_weights in (
        {"stealth": -0.1},
        {"reliability": 0.0, "signal_robustness": 0.0, "sequence_robustness": 0.0, "stealth": 0.0},
        {"unknown_metric": 1.0},
        {"reliability": float("nan")},
        {"reliability": float("inf")},
        {"reliability": True},
    ):
        with pytest.raises(ValueError):
            evaluate_adapter(dummy, messages=["0000"], is_binary=True, weights=bad_weights)  # type: ignore[arg-type]

    # DEFAULT_EVAL_WEIGHTS is immutable
    with pytest.raises(TypeError):
        DEFAULT_EVAL_WEIGHTS["stealth"] = 0.9  # type: ignore[index]


def test_adversary_evaluator_archetypes_and_edge_cases():
    # 1. Perfect self-synchronizing redundant pure CoverlessStegPort adapter (100/100 across all 4 axes)
    class PerfectRedundantAdapter(CoverlessStegPort):
        def __init__(self):
            self.embed_calls = 0
            self.returned_lists: list[tuple[list[tuple[int, int, str]], list[tuple[int, int, str]]]] = []

        def embed(self, binary_msg: str) -> list[tuple[int, int, str]]:
            self.embed_calls += 1
            if binary_msg == "":
                return []
            mid = len(binary_msg) // 2
            a, b = binary_msg[:mid], binary_msg[mid:]
            # 3-of-2 erasure + sequence index tags -> survives both drop_one and swap_adjacent,
            # unique message nonce -> 100% carrier diversity, >=8 bits/carrier on 24+ bit messages!
            cid = self.embed_calls
            carriers = [(cid, 0, f"{a}|{b}"), (cid, 1, f"{a}|{b}"), (cid, 2, f"{a}|{b}")]
            self.returned_lists.append((carriers, list(carriers)))
            return carriers

        def extract(self, payload: list[tuple[int, int, str]], source=None) -> str:
            if not payload:
                return ""
            a, b = payload[0][2].split("|", 1)
            return a + b

    # 2. Coin-flip adapter (BER == 0.50 deterministic alternating half-mismatch -> 0 survival)
    class CoinFlipAdapter(CoverlessStegPort):
        def embed(self, binary_msg: str) -> list[str]:
            return [f"flip_{i}_{binary_msg}" for i in range(max(1, len(binary_msg) // 8))]

        def extract(self, payload: list[str], source=None) -> str:
            if not payload:
                return ""
            orig = payload[0].split("_", 2)[2]
            half = len(orig) // 2
            flipped = "".join("1" if b == "0" else "0" for b in orig[:half])
            return flipped + orig[half:]  # exact 0.50 BER on even-length bitstrings

    # 3. Cover-diversity vs cover-reusing adapters (identical BER & capacity, different cover reuse)
    class DiverseNibbleAdapter(CoverlessStegPort):
        def __init__(self, reuse_covers: bool = False):
            self.reuse_covers = reuse_covers
            self._counter = 0

        def embed(self, binary_msg: str) -> list[str]:
            out: list[str] = []
            for i in range(0, len(binary_msg), 4):
                chunk = binary_msg[i : i + 4]
                tag = 0 if self.reuse_covers else self._counter
                self._counter += 1
                out.append(f"cover_{tag}:{chunk}")
            return out

        def extract(self, payload: list[str], source=None) -> str:
            if source == "corrupt":
                return "0" * (4 * len(payload))
            return "".join(item.split(":", 1)[1] for item in payload)

    # 4. Tamper-fragile adapter (raises ValueError on dropped or reordered carrier)
    class TamperFragileAdapter(CoverlessStegPort):
        def embed(self, binary_msg: str) -> tuple[str, ...]:
            return tuple(
                f"{idx}:{binary_msg[i : i + 8]}"
                for idx, i in enumerate(range(0, len(binary_msg), 8))
            )

        def extract(self, payload: tuple[str, ...], source=None) -> str:
            if not isinstance(payload, tuple) or len(payload) < 2:
                raise RuntimeError("Truncated or non-tuple carrier sequence!")
            chunks: list[str] = []
            for expected_idx, item in enumerate(payload):
                idx_str, bits = item.split(":", 1)
                if int(idx_str) != expected_idx:
                    raise ValueError("Carrier tampering detected!")
                chunks.append(bits)
            return "".join(chunks)

    corpus = ["Hello!", "Steg42", "Hello?", "Test99"]  # 48 bits each -> 16 bits/carrier for 3 carriers
    perfect = PerfectRedundantAdapter()
    perf_rep = evaluate_adapter(
        perfect,
        clean_source="clean",
        attack_sources={"noise": "noisy", "compression": "comp"},
        messages=corpus,
    )
    # embed() called once per message (reusing test_adapter_variance) & caller list never mutated
    assert perfect.embed_calls == len(corpus)
    for live_list, snapshot in perfect.returned_lists:
        assert live_list == snapshot
    assert perf_rep.reliability_score == pytest.approx(100.0)
    assert perf_rep.signal_robustness_score == pytest.approx(100.0)
    assert perf_rep.sequence_robustness_score == pytest.approx(100.0)
    assert perf_rep.stealth_score == pytest.approx(100.0)
    assert perf_rep.overall_score == pytest.approx(100.0)

    coin_rep = evaluate_adapter(
        CoinFlipAdapter(),
        clean_source="clean",
        attack_sources={"noise": "noisy"},
        messages=corpus,
    )
    assert coin_rep.reliability_score == pytest.approx(0.0)
    assert coin_rep.signal_robustness_score == pytest.approx(0.0)
    assert coin_rep.sequence_robustness_score == pytest.approx(0.0)
    assert coin_rep.overall_score < 25.0

    diverse_rep = evaluate_adapter(
        DiverseNibbleAdapter(reuse_covers=False),
        clean_source="ok",
        attack_sources={"noise": "ok"},
        messages=corpus,
    )
    reuse_rep = evaluate_adapter(
        DiverseNibbleAdapter(reuse_covers=True),
        clean_source="ok",
        attack_sources={"noise": "ok"},
        messages=corpus,
    )
    assert diverse_rep.carrier_diversity == pytest.approx(1.0)
    assert reuse_rep.carrier_diversity < 0.35
    assert reuse_rep.stealth_score < diverse_rep.stealth_score
    assert reuse_rep.overall_score < diverse_rep.overall_score

    # Tamper-fragile adapter raises on drop_one & swap_adjacent without crashing evaluate_adapter
    fragile_rep = evaluate_adapter(
        TamperFragileAdapter(),
        clean_source="ok",
        attack_sources={"noise": "ok"},
        messages=corpus,
    )
    assert fragile_rep.reliability_score == pytest.approx(100.0)
    assert fragile_rep.drop_one_ber == pytest.approx(1.0)
    assert fragile_rep.swap_adjacent_ber == pytest.approx(1.0)
    assert fragile_rep.sequence_robustness_score == pytest.approx(0.0)

    # Single opaque payload & callable attack_sources (both source-less and source-backed)
    class OpaqueIntAdapter(CoverlessStegPort):
        def embed(self, binary_msg: str) -> int:
            return int("1" + binary_msg, 2)

        def extract(self, payload: int, source=None) -> str:
            bits = bin(payload)[3:]
            return bits if source is None else bits

    opaque_rep = evaluate_adapter(
        OpaqueIntAdapter(),
        clean_source=None,
        attack_sources={"bitflip": lambda p: p ^ 1},
        messages=["Hi", "OK"],
    )
    assert opaque_rep.drop_one_ber == pytest.approx(1.0)
    assert opaque_rep.swap_adjacent_ber == pytest.approx(0.0)  # 1 carrier is immune to reordering
    assert opaque_rep.sequence_robustness_score == pytest.approx(50.0)
    assert 0.0 < opaque_rep.signal_robustness_score < 100.0
    assert "Overall:" in str(opaque_rep)
    assert opaque_rep.to_dict()["adapter_name"] == "OpaqueIntAdapter"

    # Empty attack_sources sets signal_robustness_score = 0.0 unless weighted 0.0
    no_atk = evaluate_adapter(perfect, messages=corpus)
    assert no_atk.signal_robustness_score == pytest.approx(0.0)
    assert no_atk.signal_breakdown == {}
    reweighted = evaluate_adapter(perfect, messages=corpus, weights={"signal_robustness": 0.0})
    assert reweighted.overall_score == pytest.approx(100.0)

    # Embed failure modes (([], -1, -1), None, []) & empty message list score 0 everywhere
    class AlwaysFailNoneAdapter(CoverlessStegPort):
        def embed(self, binary_msg: str):
            return None

        def extract(self, payload, source=None) -> str:
            return "0" * 16

    class AlwaysFailEmptyAdapter(CoverlessStegPort):
        def embed(self, binary_msg: str):
            return []

        def extract(self, payload, source=None) -> str:
            return ""

    empty_idx = DictBitsAdapter({"z": {"bits": "0000"}})
    for fail_ad in (AlwaysFailNoneAdapter(), AlwaysFailEmptyAdapter(), empty_idx):
        f_rep = evaluate_adapter(
            fail_ad,
            attack_sources={"noise": {"z": {"bits": "0000"}}},
            messages=["1111", "11111111"],
            is_binary=True,
        )
        assert f_rep.reliability_score == 0.0
        assert f_rep.signal_robustness_score == 0.0
        assert f_rep.sequence_robustness_score == 0.0
        assert f_rep.stealth_score == 0.0
        assert f_rep.overall_score == 0.0

    zero_msg_rep = evaluate_adapter(perfect, messages=[])
    assert zero_msg_rep.overall_score == 0.0
    assert "no adapters evaluated" in format_leaderboard([])

    # Partial embed failure (0 < fail_rate < 1) is NOT double-penalized on reliability_score
    partial_clean = {"k0": {"bits": "0101"}}
    partial_noisy = {"k0": {"bits": "0100"}}  # 1/4 = 0.25 BER -> 0.5 survival on k0
    partial_rep = evaluate_adapter(
        DictBitsAdapter(partial_clean),
        clean_source=partial_clean,
        attack_sources={"noise": partial_noisy},
        messages=["0101", "1111"],
        is_binary=True,
    )
    assert partial_rep.variance_report.embed_failure_rate == pytest.approx(0.5)
    assert partial_rep.reliability_score == pytest.approx(50.0)
    assert partial_rep.reliability_score > partial_rep.signal_robustness_score

    # Pure 2-arg extract(self, payload) without `source` kwarg + nested mutable dict/list payload
    class NestedMutatingTwoArgAdapter(CoverlessStegPort):
        def embed(self, binary_msg: str) -> dict[str, list[str]]:
            return {"bits": [binary_msg]}

        def extract(self, payload: dict[str, list[str]]) -> str:  # type: ignore[override]
            return payload["bits"].pop()

    two_arg_rep = evaluate_adapter(
        NestedMutatingTwoArgAdapter(),
        attack_sources={
            "flip_lsb": lambda p: {"bits": [p["bits"][0][:-1] + ("1" if p["bits"][0][-1] == "0" else "0")]},
        },
        messages=["Hi", "OK"],
    )
    assert two_arg_rep.reliability_score == pytest.approx(100.0)
    assert two_arg_rep.sequence_robustness_score == pytest.approx(50.0)
    assert two_arg_rep.signal_robustness_score > 70.0

    # 2-arg extract(self, payload) also works when non-None clean/attack sources are supplied
    two_arg_with_src = evaluate_adapter(
        NestedMutatingTwoArgAdapter(),
        clean_source="unused_clean_handle",
        attack_sources={"unused_src": "unused_attack_handle"},
        messages=["Hi", "OK"],
    )
    assert two_arg_with_src.reliability_score == pytest.approx(100.0)
    assert two_arg_with_src.signal_robustness_score == pytest.approx(100.0)

    # Clean extraction bug raises immediately instead of being swallowed into fake scores
    class BrokenCleanExtractAdapter(CoverlessStegPort):
        def embed(self, binary_msg: str) -> list[str]:
            return ["k0"]

        def extract(self, payload: list[str]) -> str:  # type: ignore[override]
            raise KeyError("corrupt clean index")

    with pytest.raises(KeyError, match="corrupt clean index"):
        evaluate_adapter(BrokenCleanExtractAdapter(), messages=["Hi"])

    # Positional-signature IndexedStegAdapter subclass works on sequence tampering
    class PositionalIndexedAdapter(IndexedStegAdapter):
        def encode_entry(self, entry) -> str:
            return str(entry.get("bits", ""))

        def extract(self, matched_keys, window_size, num_zeros=0, source=None) -> str:  # type: ignore[override]
            return super().extract(matched_keys, window_size=window_size, num_zeros=num_zeros, source=source)

    pos_src = {"a": {"bits": "1010"}, "b": {"bits": "0101"}, "c": {"bits": "1100"}, "d": {"bits": "0011"}}
    pos_rep = evaluate_adapter(
        PositionalIndexedAdapter(pos_src),
        clean_source=pos_src,
        messages=["1010010111000011"],
        is_binary=True,
    )
    assert pos_rep.reliability_score == pytest.approx(100.0)
    assert pos_rep.swap_adjacent_ber == pytest.approx(0.25)  # '0101' <-> '1100': 4/16 bits differ
    assert pos_rep.drop_one_ber < 1.0
    assert pos_rep.sequence_robustness_score > 0.0

    # RuntimeWarning under -Werror (short extracted chunk under attack) is handled cleanly
    short_clean = {"a": {"bits": "1111"}, "b": {"bits": "0000"}}
    short_atk = {"a": {"bits": "1"}, "b": {"bits": "0"}}
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        warn_rep = evaluate_adapter(
            DictBitsAdapter(short_clean),
            clean_source=short_clean,
            attack_sources={"truncated": short_atk},
            messages=["11110000"],
            is_binary=True,
        )
    assert warn_rep.reliability_score == pytest.approx(100.0)
    assert warn_rep.signal_robustness_score > 0.0


@pytest.mark.skipif(not REAL_H5.exists(), reason="Precomputed SAM HDF5 dataset not present")
def test_real_h5_adversary_leaderboard():
    attack_sources = {
        name: REPO_ROOT / "dataset" / f"SAM_outputs_{name}.h5"
        for name in ("noise", "compression")
        if (REPO_ROOT / "dataset" / f"SAM_outputs_{name}.h5").exists()
    }

    class MaskAreaAdapter(IndexedStegAdapter):
        def encode_entry(self, entry) -> str:
            areas = entry.get("area")
            if areas is None or len(areas) < 2:
                return ""
            return "".join("1" if d > 0 else "0" for d in np.diff(areas))

    class QuadrantPortAdapter(CoverlessStegPort):
        def __init__(self, carriers: dict[str, np.ndarray]):
            self.carriers = carriers

        @staticmethod
        def _hash(img: np.ndarray) -> str:
            h, w = img.shape[:2]
            qs = [img[: h // 2, : w // 2], img[: h // 2, w // 2 :], img[h // 2 :, : w // 2], img[h // 2 :, w // 2 :]]
            return "".join("1" if float(np.mean(q)) >= 128.0 else "0" for q in qs)

        def embed(self, binary_msg: str):
            table: dict[str, str] = {}
            for k, img in self.carriers.items():
                table.setdefault(self._hash(img), k)
            keys = [table.get(binary_msg[i : i + 4]) for i in range(0, len(binary_msg), 4)]
            return None if any(k is None for k in keys) else keys

        def extract(self, payload, source=None) -> str:
            src = self.carriers if source is None else source
            return "".join(self._hash(src[k]) for k in payload)

    rng = np.random.default_rng(0)
    c_imgs = {f"img_{i:03d}": rng.integers(0, 256, (8, 8, 3), dtype=np.uint8) for i in range(128)}
    n_imgs = {k: apply_gaussian_noise(v, variance=0.001, rng=i) for i, (k, v) in enumerate(c_imgs.items())}
    q_imgs = {k: apply_jpeg_comp(v, quality=90) for k, v in c_imgs.items()}

    ranked = compare_adapters(
        {
            "SAMAdapter(count)": SAMAdapter(REAL_H5, grid_size=16, tolerance=0.02, mode="count"),
            "SAMAdapter(binary)": SAMAdapter(REAL_H5, grid_size=16, tolerance=0.02, mode="binary"),
            "BBoxDistanceAdapter": BBoxDistanceAdapter(REAL_H5, threshold=300.0),
            "MaskAreaAdapter": MaskAreaAdapter(REAL_H5),
            "QuadrantPortAdapter": (QuadrantPortAdapter(c_imgs), c_imgs, {"noise": n_imgs, "compression": q_imgs}),
        },
        clean_source=REAL_H5,
        attack_sources=attack_sources,
    )

    assert len(ranked) == 5
    scores = [r.overall_score for r in ranked]
    assert scores == sorted(scores, reverse=True)
    for r in ranked:
        assert isinstance(r, AdversaryEvalReport)
        assert 0.0 <= r.overall_score <= 100.0
        assert r.reliability_score == pytest.approx(100.0)
        if attack_sources:
            assert set(r.signal_breakdown.keys()) == {"noise", "compression"}

    board = format_leaderboard(ranked)
    assert "#1" in board and "#5" in board
    assert ranked[0].adapter_name in board
