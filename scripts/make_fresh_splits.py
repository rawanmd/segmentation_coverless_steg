#!/usr/bin/env python3
"""Write the pre-registered DEV / TEST-A / TEST-B image lists for the fresh-image re-evaluation.

DEV    = the 500 images already in dataset/SAM_outputs_clean.h5 + 500 new train2017 images
TEST-A = every unique COCO val2017 image in dataset/imgs/val and dataset/imgs/val2017
TEST-B = 2,000 further train2017 images, disjoint from DEV
Deterministic (seed 2026). Unreadable images are dropped and logged.
"""
import hashlib
import json
import os
from pathlib import Path

import cv2
import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMGS = ROOT / "dataset" / "imgs"
OUT = ROOT / "dataset" / "splits"
SEED, N_DEV_NEW, N_TEST_B = 2026, 500, 2000


def jpgs(sub):
    return sorted(f for f in os.listdir(IMGS / sub) if f.lower().endswith(".jpg"))


def readable(rel):
    return cv2.imread(str(IMGS / rel), cv2.IMREAD_COLOR) is not None


def main():
    with h5py.File(ROOT / "dataset" / "SAM_outputs_clean.h5", "r") as f:
        existing = sorted(
            (f[k].attrs["filename"].decode() if isinstance(f[k].attrs["filename"], bytes) else str(f[k].attrs["filename"]))
            for k in f.keys() if not k.startswith("temp_")
        )
    train = jpgs("train2017")
    assert set(existing) <= set(train), "existing h5 images must all be in dataset/imgs/train2017"
    pool = sorted(set(train) - set(existing))
    perm = np.random.default_rng(SEED).permutation(pool)
    dev_new, test_b = sorted(perm[:N_DEV_NEW]), sorted(perm[N_DEV_NEW:N_DEV_NEW + N_TEST_B])

    val = {f: f"val/{f}" for f in jpgs("val")}
    for f in jpgs("val2017"):
        val.setdefault(f, f"val2017/{f}")

    splits = {
        "dev": [f"train2017/{f}" for f in existing + dev_new],
        "test_a": [val[f] for f in sorted(val)],
        "test_b": [f"train2017/{f}" for f in test_b],
    }
    names = {s: {os.path.basename(p) for p in v} for s, v in splits.items()}
    assert not (names["dev"] & names["test_a"]) and not (names["dev"] & names["test_b"]) and not (names["test_a"] & names["test_b"])

    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": SEED, "source": "dataset/imgs", "splits": {}}
    for name, rels in splits.items():
        dropped = [r for r in rels if not readable(r)]
        kept = [r for r in rels if r not in set(dropped)]
        text = "\n".join(kept) + "\n"
        (OUT / f"{name}.txt").write_text(text)
        manifest["splits"][name] = {"count": len(kept), "dropped_unreadable": dropped,
                                    "sha256": hashlib.sha256(text.encode()).hexdigest()}
        print(f"{name:<7} {len(kept):5d} images ({len(dropped)} unreadable dropped)")
    manifest["dev_existing_h5_images"] = len(existing)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
