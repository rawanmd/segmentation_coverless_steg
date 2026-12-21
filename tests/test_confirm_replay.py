"""Step 5 wiring only. All JPEGs, masks, manifests and reports here are synthetic and temporary."""
import contextlib
import hashlib
import json
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from validation import confirm, sam


class ToyMasks:
    def generate(self, image):
        h, w = image.shape[:2]
        # Exercise both the absent-mask and ordinary single-mask records.
        if image.mean() < 80:
            return []
        m = np.zeros((h, w), dtype=bool)
        m[:h//2, :w//2] = True
        return [dict(segmentation=m, area=int(m.sum()), bbox=[0, 0, w//2, h//2],
                     predicted_iou=.96, stability_score=.98, point_coords=[[1, 1]], crop_box=[0, 0, w, h])]


def test_temporary_export_integrity_and_whole_design_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(sam, "IMAGE_ROOT", tmp_path / "images")
    monkeypatch.setattr(confirm, "ROOT", tmp_path / "evaluation")
    monkeypatch.setattr(confirm, "provenance", lambda: {"synthetic": True})
    monkeypatch.setattr(sam, "load_generator", lambda _: ToyMasks())
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        inference_mode=contextlib.nullcontext,
        cuda=SimpleNamespace(get_device_name=lambda _: "synthetic")))
    (sam.IMAGE_ROOT / "train2017").mkdir(parents=True)
    # Keep 24 replicates for the decision code but shrink each fixture to two images.
    pools = {}
    for i in range(24):
        paths = pools[f"p{i+1:02d}"] = {}
        for j in (0, 1):
            rel = f"train2017/{2*i+j:012d}.jpg"
            p = sam.IMAGE_ROOT / rel
            image = np.full((64, 67, 3), 15 + 180*j + i, np.uint8)
            assert cv2.imwrite(str(p), image)
            paths[rel] = hashlib.sha256(p.read_bytes()).hexdigest()

    run = confirm.ROOT / "run01"
    confirm.write_pools(pools, None, run)
    assert len(list(run.glob("*/*.h5"))) == 144
    receipt = run / "complete.json"
    original = receipt.read_bytes()
    obj = json.loads(original)
    assert obj["provenance"]["synthetic"]
    obj["sha256"]["p24"]["crop"] = "0" * 64
    receipt.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="crop.h5"):
        confirm.score(pools, run)
    assert not (run / "report.json").exists()
    receipt.write_bytes(original)
    confirm.score(pools, run)
    report = json.loads((run / "report.json").read_text())
    assert len(report["pools"]) == 24
    assert len(report["decision"]["paired"]) == 21
    assert set(report["diagnostics"]) == set(confirm.METHODS)
    for name, diag in report["diagnostics"].items():
        assert diag["chunks"]["requests"] == 24 * 32
        assert diag["messages"]["requests"] == 24 * 45
        assert diag["chunks"]["mean_pool_ber"] == pytest.approx(report["decision"]["summary"][name]["mean_ber"])
    with pytest.raises(ValueError, match="Report already exists"):
        confirm.score(pools, run)
