"""DEV check using five global contrasts with the same spatial support as the DCT."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

import fresh_eval as fe
from coverless_steg import H5Entry
from quadratic_adapters import ZIGZAG, _mask_arrays, quadratic_mask_field, quadratic_survival
from validation.dev import DOCS, FIELDS, summarize
from validation.protocol import score_pool


def contrasts(grid):
    # Sequency 0, 1 and 2 Walsh rows. Match the five DCT positions and use every cell.
    n = len(grid)
    if n % 4 or grid.shape != (n, n):
        raise ValueError("Expected a square grid with side divisible by four")
    basis = np.repeat([[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, -1, 1]], n//4, axis=1)
    # Integer signs and float64 sums retain exact zeros on a uniform field.
    return np.array([(grid * np.outer(basis[i], basis[j])).sum() / n for i, j in ZIGZAG[:5]])


def read(condition):
    path = Path(f"dataset/fresh/SAM_dev_{condition}.h5")
    pins = dict(reversed(line.split()) for line in (DOCS / "baseline.sha256").read_text().splitlines())
    for p in (path, "dataset/splits/dev.txt"):
        if fe.sha256_file(p) != pins[str(p)]:
            raise ValueError(p)
    keys = sorted(Path(r).stem for r in Path("dataset/splits/dev.txt").read_text().split())
    rows = {}
    with h5py.File(path, "r") as f:
        if sorted(f) != keys:
            raise ValueError(condition)
        for key in keys:
            e = H5Entry(f[key])
            arrays = _mask_arrays(e)
            rec = rows[key] = {"quad_surv": quadratic_survival(e, arrays)}
            for name in FIELDS:
                grid = quadratic_mask_field(e, 32, name == "W2", arrays)
                rec[name] = contrasts(grid)
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as workers:
        cache = dict(zip(fe.CONDITIONS, workers.map(read, fe.CONDITIONS)))
    folds = fe.cv_folds(sorted(cache["clean"]))
    output = {"scope": "DEV 32x32 global Walsh signs, same first five frequency pairs, same sender and folds",
              "sha256": {p: fe.sha256_file(p) for p in ["validation/layout.py", "validation/dev.py",
                          "validation/protocol.py", "quadratic_adapters.py", "docs/adapter-validation/baseline.sha256"]}}
    for name in FIELDS:
        spec = fe.SignSpec(name, name, 0., 5, "quad")
        output[name] = summarize([score_pool(spec, cache, fold) for repeat in folds for fold in repeat])
    (DOCS / "layout.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
