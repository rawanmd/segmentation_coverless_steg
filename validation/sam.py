"""Separate, exclusive step-5 writer. The caller verifies the frozen protocol before use."""
from contextlib import ExitStack
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import re
import time
import zlib

import cv2
import h5py
import numpy as np

from coverless_steg import apply_gaussian_noise, apply_jpeg_comp

IMAGE_ROOT = Path("dataset/imgs")
CHECKPOINT_SHA256 = "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912"
SEED = 42
GENERATOR_KWARGS = {
    "points_per_side": 32, "points_per_batch": 64, "pred_iou_thresh": 0.88,
    "stability_score_thresh": 0.95, "stability_score_offset": 1.0, "box_nms_thresh": 0.7,
    "crop_n_layers": 0, "crop_nms_thresh": 0.7, "crop_overlap_ratio": 512 / 1500,
    "crop_n_points_downscale_factor": 1, "point_grids": None, "min_mask_region_area": 0,
    "output_mode": "binary_mask",
}
MASK_FIELDS = {"segmentation", "area", "bbox", "predicted_iou", "point_coords",
               "stability_score", "crop_box"}

# Standalone copy from scripts/export_fresh_sam.py, whose top level triggers external I/O.
NOISE_VAR, JPEG_Q, RESIZE_SCALE, RESIZE_JPEG_Q, GAMMA, CROP_KEEP = 0.001, 90, 0.75, 75, 0.8, 0.90
ATTACK_SPEC = {
    "clean": "none",
    "noise": f"gaussian mean=0 var={NOISE_VAR} on [0,1] RGB; seed=42+crc32(filename)",
    "compression": f"jpeg quality={JPEG_Q} (cv2)",
    "resize_jpeg": f"cv2.resize x{RESIZE_SCALE} INTER_AREA then jpeg quality={RESIZE_JPEG_Q}",
    "gamma": f"gamma {GAMMA} on [0,1] RGB, rounded to uint8",
    "crop": f"centre crop keeping {CROP_KEEP:.0%} of width and height",
}
CONDITIONS = list(ATTACK_SPEC)


def attack(img, cond, filename):
    if cond == "clean":
        return img
    if cond == "noise":
        return apply_gaussian_noise(img, variance=NOISE_VAR, rng=42 + zlib.crc32(filename.encode()))
    if cond == "compression":
        return apply_jpeg_comp(img, quality=JPEG_Q)
    if cond == "resize_jpeg":
        h, w = img.shape[:2]
        small = cv2.resize(img, (max(1, round(w * RESIZE_SCALE)), max(1, round(h * RESIZE_SCALE))), interpolation=cv2.INTER_AREA)
        return apply_jpeg_comp(small, quality=RESIZE_JPEG_Q)
    if cond == "gamma":
        lut = np.round(255.0 * (np.arange(256) / 255.0) ** GAMMA).clip(0, 255).astype(np.uint8)
        return lut[img]
    if cond == "crop":
        h, w = img.shape[:2]
        ch, cw = round(h * CROP_KEEP), round(w * CROP_KEEP)
        y0, x0 = (h - ch) // 2, (w - cw) // 2
        return np.ascontiguousarray(img[y0:y0 + ch, x0:x0 + cw])
    raise ValueError(cond)


def load_generator(checkpoint: Path):
    """Fail closed if the local weights, generator defaults or target backend differ."""
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("Local checkpoint differs from the DEV SHA256 pin")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

    if not torch.cuda.is_available():
        raise RuntimeError("The frozen generator requires CUDA")
    defaults = {name: p.default for name, p in inspect.signature(SamAutomaticMaskGenerator).parameters.items()
                if name != "model"}
    if defaults != GENERATOR_KWARGS:
        raise RuntimeError("Unexpected SAM generator signature or defaults")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = sam_model_registry["vit_b"](checkpoint=str(checkpoint)).eval().to(device="cuda")
    return SamAutomaticMaskGenerator(model, **GENERATOR_KWARGS)


def _decode(rel, digest):
    """Hash and decode the same bytes. Only the frozen train2017 namespace is eligible."""
    if not re.fullmatch(r"train2017/[0-9]{12}\.jpg", rel):
        raise ValueError(f"Unexpected image path {rel}")
    raw = (IMAGE_ROOT / rel).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Image SHA256 mismatch for {rel}")
    bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Unreadable JPEG {rel}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _write_entry(f, rel, digest, img, outputs):
    height, width = img.shape[:2]
    for m in outputs:
        if (set(m) != MASK_FIELDS or m["segmentation"].shape != (height, width)
                or not all(np.isfinite(m[k]).all() for k in MASK_FIELDS - {"segmentation"})
                or m["segmentation"].dtype != np.bool_ or m["area"] != np.count_nonzero(m["segmentation"])):
            raise ValueError(f"Unexpected mask schema or geometry for {rel}")
    group = f.create_group(Path(rel).stem)
    group.attrs.update(image_path=rel, filename=Path(rel).name, sha256=digest, mask_count=len(outputs),
                       height=height, width=width, r_mean=float(np.mean(img[:, :, 0])))
    if outputs:
        for field in sorted(MASK_FIELDS):
            group.create_dataset(field, data=np.stack([m[field] for m in outputs]),
                                 compression="gzip", compression_opts=4)


def export_pool(paths, out_dir: Path, pool, generator, provenance):
    """Write one new pool. Interrupted directories are incomplete and cannot be resumed."""
    if out_dir.exists():
        raise FileExistsError(out_dir)
    if not paths or len({Path(rel).stem for rel in paths}) != len(paths):
        raise ValueError("Empty pool or repeated image IDs")
    import torch

    metadata = json.dumps(provenance, sort_keys=True, allow_nan=False)
    out_dir.mkdir(parents=True, exist_ok=False)
    files = {c: out_dir / f"{c}.h5" for c in CONDITIONS}
    start = time.perf_counter()
    with ExitStack() as stack, torch.inference_mode():
        handles = {c: stack.enter_context(h5py.File(p, "x")) for c, p in files.items()}
        for c, f in handles.items():
            f.attrs.update(pool=pool, condition=c, attack=ATTACK_SPEC[c], provenance=metadata)
        for i, (rel, digest) in enumerate(sorted(paths.items()), 1):
            rgb = _decode(rel, digest)
            for c, f in handles.items():
                image = attack(rgb, c, Path(rel).name)
                _write_entry(f, rel, digest, image, generator.generate(image))
            if i % 100 == 0 or i == len(paths):
                print(f"{pool} {i}/{len(paths)} images, {time.perf_counter()-start:.1f}s", flush=True)
        for f in handles.values():
            if set(f) != {Path(rel).stem for rel in paths}:
                raise ValueError("Partial pool")
    return files
