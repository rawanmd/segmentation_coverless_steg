"""Descriptive DEV-only mask persistence. Run python -m validation.persistence from the repo root."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
import time

import cv2
import h5py
import numpy as np

from coverless_steg import H5Entry
from fresh_eval import CONDITIONS, sha256_file
from quadratic_adapters import WINNERS, _mask_arrays, quadratic_survival

DOCS = Path("docs/adapter-validation")
PATHS = {c: Path(f"dataset/fresh/SAM_dev_{c}.h5") for c in CONDITIONS}
ATTACKS = CONDITIONS[1:]


def project(mask, attack, shape):
    """Replay geometry of scripts/export_fresh_sam.py:attack on binary support."""
    h, w = mask.shape
    if attack == "crop":
        ch, cw = round(h * 0.90), round(w * 0.90)
        y, x = (h - ch) // 2, (w - cw) // 2
        mask = mask[y:y + ch, x:x + cw]
    elif attack == "resize_jpeg":
        size = (round(w * 0.75), round(h * 0.75))
        mask = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA) >= 0.5
    if mask.shape != shape:
        raise ValueError(f"{attack} geometry disagrees with export")
    return mask


def best_iou(mask, candidates):
    """None when no reference pixels survive geometry, zero if no candidate exists."""
    n = np.count_nonzero(mask)
    if not n:
        return None
    best = 0.0
    for candidate in candidates:
        intersection = np.count_nonzero(candidate & mask)
        best = max(best, intersection / (n + np.count_nonzero(candidate) - intersection))
    return best


def clean_features(arrays):
    masks, areas, stability, predicted = arrays
    i = int(areas.argmax())
    safe = (stability >= 0.965) & (predicted >= 0.92)
    a2 = areas ** 2
    energy = float(a2[safe].sum() / (a2.sum() + 1e-12))
    background = float(min(1.0, areas[i] / (1.0 - masks.any(axis=0).mean() + 1e-6)))
    sigma = quadratic_survival({}, arrays)
    if abs(sigma - energy * background) > 1e-14:
        raise ValueError("Survival factors disagree with adapter")
    return masks[i], dict(stability=stability[i], predicted_iou=predicted[i], area=areas[i],
                          safe=safe[i], energy=energy, background=background, sigma=sigma)


def read(group, adapters):
    entry = H5Entry(group)
    arrays = _mask_arrays(entry)
    signs = {name: ad.coefficients(entry, arrays) > 0 for name, ad in adapters.items()}
    return arrays, signs


def measure(keys):
    adapters = {name: cls() for name, (cls, _) in WINNERS.items()}
    rows = {a: [] for a in ATTACKS}
    with ExitStack() as stack:
        files = {c: stack.enter_context(h5py.File(path, "r")) for c, path in PATHS.items()}
        for key in keys:
            clean, signs = read(files["clean"][key], adapters)
            if clean is None:
                continue
            mask, features = clean_features(clean)
            for a in ATTACKS:
                group = files[a][key]
                arrays, attacked = read(group, adapters)
                shape = int(group.attrs["height"]), int(group.attrs["width"])
                iou = best_iou(project(mask, a, shape), arrays[0] if arrays else ())
                if iou is not None:
                    errors = {w: int(np.count_nonzero(signs[w] != attacked[w])) for w in WINNERS}
                    rows[a].append(dict(**features, **errors, best_iou=iou, missing=arrays is None))
    return rows


def summarize(rows):
    if not rows:
        return {"n": 0}
    n = len(rows)
    errors = {w: int(sum(r[w] for r in rows)) for w in WINNERS}
    return dict(n=n, mean_best_iou=float(np.mean([r["best_iou"] for r in rows])),
                persistent=int(sum(r["best_iou"] >= 0.5 for r in rows)),
                sign_errors=errors, flip_rate={w: e / (5*n) for w, e in errors.items()})


def strata(rows, n):
    # Sender thresholds, majority safe energy, undemoted background and majority overlap.
    cuts = {"stability": 0.965, "predicted_iou": 0.92, "safe": 1, "energy": 0.5,
            "background": 1, "sigma": 0.5, "best_iou": 0.5}
    groups = {}
    for field, threshold in cuts.items():
        high = [r for r in rows if r[field] >= threshold]
        low = [r for r in rows if r[field] < threshold]
        groups[field] = dict(threshold=threshold, below=summarize(low), at_or_above=summarize(high))
    # A large mask can be easier to match and more stable. Check the same association
    # within coarse area strata. This is descriptive and leaves residual confounding.
    by_area = {}
    for lo, hi in [(0, .25), (.25, .5), (.5, 1.0)]:
        subset = [r for r in rows if lo < r["area"] <= hi]
        by_area[f"({lo},{hi}]"] = {str(flag): summarize([r for r in subset if r["safe"] == flag])
                                    for flag in (False, True)}
    return dict(no_visible_reference=n-len(rows), missing_attacked_masks=int(sum(r["missing"] for r in rows)),
                total=summarize(rows), by_threshold=groups, largest_safe_by_area=by_area)


def run():
    start = time.perf_counter()
    baseline = {name: digest for digest, name in
                (line.split(maxsplit=1) for line in (DOCS / "baseline.sha256").read_text().splitlines())}
    split = Path("dataset/splits/dev.txt")
    for p in (split, *PATHS.values()):
        if sha256_file(p) != baseline[str(p)]:
            raise ValueError(f"File changed: {p}")
    keys = sorted(Path(s).stem for s in split.read_text().splitlines())
    for c, p in PATHS.items():
        with h5py.File(p, "r") as f:
            if sorted(f) != keys or f.attrs["split"] != "dev" or f.attrs["condition"] != c:
                raise ValueError(f"Unexpected members or metadata: {p}")
    with ProcessPoolExecutor(max_workers=3) as workers:
        parts = list(workers.map(measure, [keys[i::3] for i in range(3)]))
    results = {a: strata([r for part in parts for r in part[a]], len(keys)) for a in ATTACKS}
    return {
        "scope": "Exploratory DEV H5 replay. Each image contributes once per attack before carrier selection.",
        "images": len(keys),
        "sha256": {str(p): sha256_file(p) for p in
                   ("validation/persistence.py", "quadratic_adapters.py", DOCS / "baseline.sha256")},
        "geometry": "First maximum-area clean mask, centre crop or area resize at >=0.5 occupancy as appropriate.",
        "persistence": "Best IoU with any attacked mask >=0.5. Empty attacked set scores 0. "
                       "Exclude absent clean or invisible projected references and count separately.",
        "safe": "Largest clean mask stability >=0.965 and predicted IoU >=0.92. Energy and background "
                "are E_safe and B for the entire clean image. Sign errors out of 5*n for each adapter.",
        "limits": "Geometry is a proxy. Semantic identity, causality, optimality and detectability are Unknown. "
                  "Small strata can be noisy. Attacks reuse images. These are descriptive counts.",
        "attacks": results, "elapsed_seconds": round(time.perf_counter() - start, 2),
    }


if __name__ == "__main__":
    result = run()
    (DOCS / "persistence.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, report in result["attacks"].items():
        print(name, report["total"])
    print("elapsed seconds", result["elapsed_seconds"])
