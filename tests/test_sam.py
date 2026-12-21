"""Synthetic attack and input guards only. No inference or mask export."""
import ast
import hashlib
import json
from pathlib import Path
import zlib

import cv2
import h5py
import numpy as np
import pytest

from coverless_steg import apply_gaussian_noise, apply_jpeg_comp
from validation import sam


def test_match_historical_attacks():
    # Never execute the old script's download, unzip, checkpoint load or export code.
    script = Path("scripts/export_fresh_sam.py")
    body = ast.parse(script.read_text()).body
    start = next(i for i, node in enumerate(body)
                 if isinstance(node, ast.Assign) and "NOISE_VAR" in ast.unparse(node.targets[0]))
    end = next(i for i, node in enumerate(body)
               if isinstance(node, ast.FunctionDef) and node.name == "attack")
    scope = dict(cv2=cv2, np=np, zlib=zlib, apply_gaussian_noise=apply_gaussian_noise, apply_jpeg_comp=apply_jpeg_comp)
    exec(compile(ast.Module(body=body[start:end+1], type_ignores=[]), str(script), "exec"), scope)
    assert sam.ATTACK_SPEC == scope["ATTACK_SPEC"]
    assert sam.CONDITIONS == ["clean", "noise", "compression", "resize_jpeg", "gamma", "crop"]
    image = np.random.default_rng(53).integers(0, 256, (83, 127, 3), dtype=np.uint8)
    for name in ("000000000001.jpg", "000000000002.jpg"):
        for condition in sam.CONDITIONS:
            actual = sam.attack(image, condition, name)
            expected = scope["attack"](image, condition, name)
            np.testing.assert_array_equal(actual, expected)
            assert actual.dtype == np.uint8
    with pytest.raises(ValueError):
        sam.attack(image, "unplanned", name)


def test_pin_matches_dev():
    path = Path("dataset/fresh/SAM_dev_clean.h5")
    if not path.is_file():
        pytest.skip("DEV export unavailable")
    with h5py.File(path, "r") as f:
        assert json.loads(f.attrs["provenance"])["checkpoint_sha256"] == sam.CHECKPOINT_SHA256
        assert set(f[next(iter(f))]) == sam.MASK_FIELDS


def test_fail_closed_before_inference_or_write(tmp_path):
    with pytest.raises(ValueError, match="SHA256"):
        sam.load_generator(Path(__file__))
    with pytest.raises(FileExistsError):
        sam.export_pool({}, tmp_path, "p01", None, {})
    with pytest.raises(ValueError, match="Empty pool"):
        sam.export_pool({}, tmp_path / "p01", "p01", None, {})
    assert not list(tmp_path.iterdir())


def test_source_integrity(tmp_path, monkeypatch):
    monkeypatch.setattr(sam, "IMAGE_ROOT", tmp_path)
    image = np.random.default_rng(21).integers(0, 256, (62, 93, 3), dtype=np.uint8)
    rel = "train2017/000000000001.jpg"
    p = tmp_path / rel
    p.parent.mkdir()
    assert cv2.imwrite(str(p), image)
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    expected = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    np.testing.assert_array_equal(sam._decode(rel, digest), expected)
    with pytest.raises(ValueError, match="path"):
        sam._decode("../" + rel, digest)
    with pytest.raises(ValueError, match="SHA256"):
        sam._decode(rel, "0" * 64)
    with pytest.raises(ValueError, match="geometry"):
        sam._write_entry(None, rel, digest, image, [{"segmentation": np.ones((3, 4), bool)}])


def test_reject_nonfinite_mask_scores():
    image = np.zeros((40, 40, 3), np.uint8)
    mask = dict.fromkeys(sam.MASK_FIELDS, 1)
    mask.update(segmentation=np.ones((40, 40), bool), area=1600, stability_score=np.nan)
    with pytest.raises(ValueError, match="mask schema"):
        sam._write_entry(None, "test", "digest", image, [mask])
