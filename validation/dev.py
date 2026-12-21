"""DEV-only paired controls. Run with python -m validation.dev from the checkout."""
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

import fresh_eval as fe
from coverless_steg import H5Entry, calculate_grid_means
from quadratic_adapters import WINNERS, _mask_arrays
from validation.protocol import ATTACKS, score_pool

DOCS = Path("docs/adapter-validation")
FIELDS = {"W1": "a2_noramp", "W2": "a2_ramp"}


def extra_features(group):
    rec = fe.image_features(group)
    arrays = _mask_arrays(H5Entry(group))
    if arrays is None:
        seg = np.zeros((0, rec["height"], rec["width"]), bool)
        area = stab = iou = np.empty(0)
    else:
        seg, area, stab, iou = arrays
    safe = (stab >= .965) & (iou >= .92)
    rec["E"] = float(np.sum(area[safe]**2) / (np.sum(area**2) + 1e-12))
    rec["B"] = float(min(1., rec["a1"] / (1 - rec["cov"] + 1e-6)))
    if rec["E"] * rec["B"] != rec["quad_surv"]:
        raise ValueError("Survival decomposition differs")
    grids = {}
    for name, field_name in FIELDS.items():
        ramp = np.clip((stab - .95) / .015, 0, 1) if name == "W2" else np.ones_like(stab)

        def field(power, cutoff):
            weights = (area ** power) * ramp
            if weights.sum() <= 1e-12:
                return np.zeros(seg.shape[1:])
            weights /= weights.sum()
            keep = weights > cutoff
            return np.tensordot(weights[keep], seg[keep], axes=(0, 0))

        base = field(2., 1e-4)
        grid = grids[name] = calculate_grid_means(base, 32)
        if not np.array_equal(fe._dct_coeffs(grid, 5), rec["qdct_" + field_name][:5]):
            raise ValueError("Baseline coefficients differ")
        for n in (16, 64):
            rec[f"{name}_{n}"] = fe._dct_coeffs(calculate_grid_means(base, n), 5)
        rec[name + "_neighbors"] = fe._neighbor_diffs(grid)[:5]
        rec[name + "_uncut"] = fe._dct_coeffs(calculate_grid_means(field(2., 0), 32), 5)
        if name == "W1":
            rec["qdct_a1_noramp"] = fe._dct_coeffs(calculate_grid_means(field(1., 1e-4), 32), 5)
    rec["grid_mae"] = float(np.mean(abs(grids["W1"] - grids["W2"])))
    return rec


def read_dev(condition):
    p = Path(f"dataset/fresh/SAM_dev_{condition}.h5")
    pins = dict(reversed(line.split()) for line in (DOCS / "baseline.sha256").read_text().splitlines())
    for path in [p, "dataset/splits/dev.txt", "fresh_eval.py", "finalists.json"]:
        if fe.sha256_file(path) != pins[str(path)]:
            raise ValueError(path)
    keys = sorted(Path(r).stem for r in Path("dataset/splits/dev.txt").read_text().split())
    with h5py.File(p, "r") as f:
        if sorted(f) != keys or len(keys) != 1000 or f.attrs["condition"] != condition or f.attrs["split"] != "dev":
            raise ValueError(condition)
        return {k: extra_features(f[k]) for k in keys}


class SingleFactor(fe.SignSpec):
    def margins(self, rec):
        return self.raw_margins(rec) * rec[self.name[-1]]


def methods():
    meta, _ = fe.load_finalists()
    # Refit S1 and A1 thresholds on training folds only, never on the held-out pool.
    variants = {row["id"]: fe.REGISTRY[row["id"]].make() for row in meta["finalists"]}
    for name, (_, fid) in WINNERS.items():
        base = variants[name] = variants.pop(fid)
        field = base.field
        variants[name + "_first"] = fe.SignSpec(name, field, 0., 5, "none")
        variants[name + "_margin"] = fe.SignSpec(name, field, 0., 5, "margin")
        for factor in ("E", "B"):
            label = name + "_" + factor
            variants[label] = SingleFactor(label, field, 0., 5)
        for tag, vector in [("linear", field.replace("a2", "a1")), ("uncut", name + "_uncut"),
                            ("16", name + "_16"), ("64", name + "_64"), ("neighbors", name + "_neighbors"),
                            ("neighbors3", "q3_" + FIELDS[name])]:
            variants[name + "_" + tag] = fe.SignSpec(name, vector, 0., 5, "quad")
    variants["union"] = fe.REGISTRY["quad_dct|quad|field=union"].make()
    return variants


def summarize(results):
    def mean(values):
        return float(np.mean(list(values)))

    summary = {"mean_sel5": mean(x["sel5"] for x in results),
               "missing": sum(32 - len(x["heads"]) for x in results)}
    for metric in ("chunks", "messages"):
        records = [x[metric] for x in results]
        widths = sum((Counter(r["widths"]) for r in records), Counter())
        summary[metric] = {
            "ber": mean(r["ber"] for r in records),
            "fold_sd": float(np.std([r["ber"] for r in records])),
            "per_attack": {a: mean(r["per_attack_ber"][a] for r in records) for a in ATTACKS},
            "failures": widths[-1], "widths": dict(widths),
            "bits_per_carrier": sum(r["delivered_bits"] for r in records) / sum(r["transmissions"] for r in records),
        }
    return summary


def alternatives(spec, cache, keys, result):
    # Hindsight diagnostic only, never used to rank.
    prep = fe.precompute(spec, cache, keys)
    table = prep.at(5)
    errors = np.sum(list(table["flips"].values()), axis=0)
    saving = {}
    for b, k in result["heads"].items():
        group = table["prefix"] == int(b, 2)
        diff = int(errors[keys.index(k)] - errors[group].min())
        if diff:
            saving[b] = diff
    return saving


def run():
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=6) as pool:
        cache = dict(zip(fe.CONDITIONS, pool.map(read_dev, fe.CONDITIONS)))
    keys = sorted(cache["clean"])
    folds = [f for repeat in fe.cv_folds(keys) for f in repeat]
    print("DEV inputs checked", time.perf_counter() - start, flush=True)
    variants = methods()
    results, heads = {}, {}
    for name, spec in variants.items():
        scores = []
        for fold in folds:
            if spec.needs_fit:
                held = set(fold)
                spec.fit([cache["clean"][k] for k in keys if k not in held])
            scores.append(score_pool(spec, cache, fold))
        out = results[name] = summarize(scores)
        if name in WINNERS or name.endswith(("_first", "_margin")):
            out["full_dev"] = score_pool(spec, cache, keys)
        if name in WINNERS:
            heads[name] = [s["heads"] for s in scores]
            out["better_alternative_savings_in_errors"] = alternatives(spec, cache, keys, out["full_dev"])
            expected = dict(W1=(.073704, 71, .074475), W2=(.083601, 63, .084125))[name]
            actual = round(out["mean_sel5"], 6), out["missing"], round(out["chunks"]["ber"], 6)
            if actual != expected:
                raise ValueError((name, "DEV regression", expected, actual))
        print(name, out["mean_sel5"], out["chunks"]["ber"], flush=True)

    ramp = {}
    for c in fe.CONDITIONS:
        delta = np.array([r["grid_mae"] for r in cache[c].values()])
        changed = sum(variants["W1"].bits(r) != variants["W2"].bits(r) for r in cache[c].values())
        ramp[c] = {"changed_hashes": changed, "mean_grid_mae": float(delta.mean()),
                   "p95_grid_mae": float(np.quantile(delta, .95)), "changed_grids": int((delta > 0).sum())}
    def compare(pairs):
        counts = Counter()
        for left, right in pairs:
            common = left.keys() & right.keys()
            counts["both_occupied"] += len(common)
            counts["one_occupied"] += len(left.keys() ^ right.keys())
            counts["same_head"] += sum(left[b] == right[b] for b in common)
        return dict(counts)
    ramp["folds"] = compare(zip(heads["W1"], heads["W2"]))
    ramp["full_dev"] = compare([(results["W1"]["full_dev"]["heads"], results["W2"]["full_dev"]["heads"])])
    return {"scope": "Exploratory DEV only, 20 x 5 held-out pools of 200, seeds 1000..1019",
            "sha256": {str(p): fe.sha256_file(p) for p in [Path(__file__).relative_to(Path.cwd()), "validation/protocol.py",
                                                            "fresh_eval.py", "finalists.json", DOCS / "baseline.sha256"]},
            "ramp": ramp, "results": results, "elapsed_seconds": round(time.perf_counter() - start, 2)}


if __name__ == "__main__":
    (DOCS / "dev.json").write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n")
