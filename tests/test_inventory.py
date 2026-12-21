"""Synthetic checks of JPEG eligibility, exhaustive radius search and freeze protection."""

from hashlib import sha256

import cv2
import numpy as np
import pytest

from validation import inventory as inv


def test_jpeg_readability_size_and_pixel_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(inv, "IMAGES", tmp_path)

    def inspect(raw):
        path = tmp_path / "photo.jpg"
        path.write_bytes(raw)
        return inv.inspect(path)

    def jpeg(height):
        ok, encoded = cv2.imencode(".jpg", np.zeros((height, 64, 3), dtype=np.uint8))
        assert ok
        return encoded.tobytes()

    assert inspect(b"").problem == "decode_failed"
    assert inspect(jpeg(43)).problem == "too_small"
    raw = jpeg(44)
    original = inspect(raw)
    assert not original.problem and original.shape == (44, 64)
    assert original.digest == sha256(raw).hexdigest()
    # JPEG comment changes the file digest without changing decoded pixels.
    changed = inspect(raw[:2] + b"\xff\xfe\x00\x05abc" + raw[2:])
    assert original.digest != changed.digest
    assert original.pixels == changed.pixels and original.phash == changed.phash


def test_full_radius_search_keeps_all_pairs_including_earlier_exclusions():
    def row(path, bits):
        return inv.Image(path, path, (50, 50), path, bits)

    rows = [row("historical", 0), row("a", 0xff), row("b", 0xffff),
            row("c", 0xffffff), row("nine", 0x1ff << 32)]
    excluded, pairs = inv.duplicates(rows, {"a", "b", "c", "nine"})
    assert excluded == {"a", "b", "c"}
    assert [(m["first"], m["second"], m["distance"]) for m in pairs] == [
        ("a", "historical", 8), ("a", "b", 8), ("b", "c", 8),
    ]


def test_freeze_allows_only_verification(tmp_path, monkeypatch):
    monkeypatch.setattr(inv, "OUT", tmp_path)
    inv.save_or_verify("original", {"eligible": 3, "metadata_audit": {"matched": 3}})
    (tmp_path / "freeze.json").write_text("{}")
    initial = {p: p.read_bytes() for p in tmp_path.iterdir()}
    no_metadata = {"eligible": 3, "metadata_audit": "Unknown"}
    inv.save_or_verify("original", no_metadata)
    with pytest.raises(ValueError, match="differs"):
        inv.save_or_verify("changed", no_metadata)
    with pytest.raises(ValueError, match="differs"):
        inv.save_or_verify("original", {**no_metadata, "eligible": 2})
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == initial
