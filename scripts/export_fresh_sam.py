#!/usr/bin/env python3
"""Headless twin of 07_generate_fresh_sam_h5.ipynb for a Colab GPU VM (same SAM settings, attacks and exporter code).

Generated from the notebook's cell sources. Expects in $STEG_WORK (default /content/work):
coverless_steg.py, splits/{dev,test_a,test_b}.txt + manifest.json, fresh_images.zip.
Usage:  python export_fresh_sam.py pilot            # 10 DEV images, timing only, outputs deleted
        python export_fresh_sam.py dev test_a test_b
Outputs: $STEG_WORK/fresh/SAM_{split}_{condition}.h5, with atomic snapshots in $STEG_WORK/snap/ after every chunk.
"""
import os, sys, shutil, zipfile, hashlib, json, time
from pathlib import Path

WORK = Path(os.environ.get("STEG_WORK", "/content/work"))
CHECKPOINT = WORK / "sam_vit_b_01ec64.pth"
sys.path.insert(0, str(WORK))
IMG_ROOT = WORK / "imgs"
if not (IMG_ROOT / ".unzipped").exists():
    with zipfile.ZipFile(WORK / "fresh_images.zip") as z:
        z.extractall(IMG_ROOT)
    (IMG_ROOT / ".unzipped").touch()
manifest = json.loads((WORK / "splits" / "manifest.json").read_text())
SPLITS = {}
for name, meta in manifest["splits"].items():
    text = (WORK / "splits" / f"{name}.txt").read_text()
    assert hashlib.sha256(text.encode()).hexdigest() == meta["sha256"], f"{name}.txt differs from manifest"
    SPLITS[name] = text.split()
    missing = [r for r in SPLITS[name] if not (IMG_ROOT / r).exists()]
    assert not missing, f"{len(missing)} images of {name} missing, e.g. {missing[:3]}"
print({k: len(v) for k, v in SPLITS.items()}, flush=True)


import torch
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

if not CHECKPOINT.exists():
    import urllib.request
    urllib.request.urlretrieve(f"https://dl.fbaipublicfiles.com/segment_anything/{CHECKPOINT.name}", CHECKPOINT)
device = "cuda" if torch.cuda.is_available() else "cpu"
sam = sam_model_registry["vit_b"](checkpoint=str(CHECKPOINT)).to(device=device)
mask_generator = SamAutomaticMaskGenerator(sam)  # defaults, as in 01_generate_sam_h5.ipynb

ckpt_sha = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
try:
    import segment_anything
    sam_version = getattr(segment_anything, "__version__", "git")
except Exception:
    sam_version = "unknown"
PROVENANCE = {
    "sam_model": "vit_b", "checkpoint": CHECKPOINT.name, "checkpoint_sha256": ckpt_sha,
    "generator": "SamAutomaticMaskGenerator(defaults)", "segment_anything": sam_version,
    "torch": torch.__version__, "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
}
print(PROVENANCE)


import queue, threading, zlib
from contextlib import nullcontext
import cv2
import h5py
import numpy as np
from coverless_steg import apply_gaussian_noise, apply_jpeg_comp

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


def _write_entry(h5, key, rel, img, outputs):
    # Same schema as coverless_steg.generate_sam_h5 (+ temp-group-then-move for crash safety).
    tmp = f"temp_{key}"
    if tmp in h5:
        del h5[tmp]
    g = h5.create_group(tmp)
    g.attrs["image_path"] = rel
    g.attrs["filename"] = os.path.basename(rel)
    g.attrs["mask_count"] = len(outputs)
    g.attrs["height"] = int(img.shape[0])
    g.attrs["width"] = int(img.shape[1])
    g.attrs["r_mean"] = float(np.mean(img[:, :, 0]))
    if outputs:
        for field in outputs[0].keys():
            g.create_dataset(field, data=np.stack([m[field] for m in outputs]), compression="gzip", compression_opts=4)
    h5.move(tmp, key)


def export_split(split, rels, out_dir, drive_dir=None, chunk=100, conditions=CONDITIONS, generator=None):
    # Run SAM on every (image, condition) not yet exported; resumable; copies finished chunks to drive_dir.
    generator = generator or mask_generator
    out_dir, drive_dir = Path(out_dir), (Path(drive_dir) if drive_dir else None)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {c: out_dir / f"SAM_{split}_{c}.h5" for c in conditions}
    if drive_dir:
        drive_dir.mkdir(parents=True, exist_ok=True)
        for c, p in paths.items():  # resume from Drive after a runtime reset
            if not p.exists() and (drive_dir / p.name).exists():
                shutil.copy(drive_dir / p.name, p)
    done = {}
    for c, p in paths.items():
        if p.exists():
            with h5py.File(p, "r") as f:
                done[c] = {k for k in f.keys() if not k.startswith("temp_")}
        else:
            done[c] = set()
    todo = [r for r in rels if any(Path(r).stem not in done[c] for c in conditions)]
    print(f"[{split}] {len(rels) - len(todo)}/{len(rels)} images already complete, {len(todo)} to go")
    t_start, n_runs = time.perf_counter(), 0
    for i in range(0, len(todo), chunk):
        batch = todo[i:i + chunk]
        files = {c: h5py.File(p, "a") for c, p in paths.items()}
        for c, f in files.items():
            f.attrs["split"], f.attrs["condition"], f.attrs["attack"] = split, c, ATTACK_SPEC[c]
            f.attrs["provenance"] = json.dumps(globals().get("PROVENANCE", {}))
        q = queue.Queue(maxsize=4)

        def writer():
            while (item := q.get()) is not None:
                _write_entry(*item)

        th = threading.Thread(target=writer)
        th.start()
        try:
            with (torch.inference_mode() if "torch" in globals() else nullcontext()):
                for rel in batch:
                    key = Path(rel).stem
                    bgr = cv2.imread(str(IMG_ROOT / rel))
                    if bgr is None:
                        raise ValueError(f"Could not read {rel}")
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    for c in conditions:
                        if key in done[c]:
                            continue
                        img = attack(rgb, c, os.path.basename(rel))
                        q.put((files[c], key, rel, img, generator.generate(img)))
                        done[c].add(key)
                        n_runs += 1
        finally:
            q.put(None)
            th.join()
            for f in files.values():
                f.close()
        if drive_dir:  # atomic copy, so a concurrent download never sees a half-written file
            for p in paths.values():
                tmp_copy = drive_dir / f".{p.name}.part"
                shutil.copy(p, tmp_copy)
                os.replace(tmp_copy, drive_dir / p.name)
        el = time.perf_counter() - t_start
        print(f"[{split}] {min(i + chunk, len(todo))}/{len(todo)} images | {n_runs} SAM runs | "
              f"{el / max(n_runs, 1):.2f}s/run | elapsed {el / 60:.1f} min", flush=True)
    return paths


if __name__ == "__main__":
    chunk = int(os.environ.get("STEG_CHUNK", "100"))
    for split in sys.argv[1:]:
        if split == "pilot":
            export_split("pilot", SPLITS["dev"][:10], WORK / "pilot", drive_dir=None, chunk=5)
            shutil.rmtree(WORK / "pilot")
            continue
        export_split(split, SPLITS[split], WORK / "fresh", drive_dir=WORK / "snap", chunk=chunk)
    print("ALL DONE", flush=True)
