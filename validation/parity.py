"""Historical five-bit regression only. Run .venv/bin/python -m validation.parity from the repo root."""

import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from pathlib import Path

import cv2
import h5py
import numpy as np

import fresh_eval as fe
from coverless_steg import H5Entry, compute_bit_errors, string_to_binary
from quadratic_adapters import WINNERS

DOCS = Path("docs/adapter-validation")
PREFIX = {"test_a": "a/", "test_b": "b/"}
ATTACKS = fe.CONDITIONS[1:]
MESSAGES = fe.MESSAGES + fe.MESSAGES_40
CHUNKS = [format(i, "05b") for i in range(32)]
# Pooled error counts, split ranks and six-place library BER from HANDOFF.md.
EXPECTED = {"W1": ([2, 0, 10, 0, 5], [2, 2], 0.022439), "W2": ([3, 2, 14, 0, 7], [1, 4], 0.029401)}


def require(ok, context):
    if not ok:
        raise ValueError(f"Parity check failed: {context}")


def export(split, condition):
    return Path(f"dataset/fresh/SAM_{split}_{condition}.h5")


def verify_inputs(meta):
    baseline = {name: digest for digest, name in
                (line.split(maxsplit=1) for line in (DOCS / "baseline.sha256").read_text().splitlines())}
    split_dir = Path("dataset/splits")
    manifest = split_dir / "manifest.json"
    files = ["finalists.json", "coverless_steg.py", "fresh_eval.py", manifest]
    files += [split_dir / f"{s}.txt" for s in ("dev", *PREFIX)]
    files += [export(s, c) for s in PREFIX for c in fe.CONDITIONS]
    for path in files:
        require(fe.sha256_file(path) == baseline[str(path)], path)
    require(Path(fe.__file__).resolve() == Path("fresh_eval.py").resolve(), fe.__file__)
    require(meta["sha256"]["fresh_eval.py"] == baseline["fresh_eval.py"], "evaluator pin")
    require(meta["attacks"] == list(ATTACKS), "attack list")
    stems = {}
    for split, info in json.loads(manifest.read_text())["splits"].items():
        path = split_dir / f"{split}.txt"
        require(baseline[str(path)] == info["sha256"] == meta["sha256"][path.name], path)
        keys = sorted(Path(line).stem for line in path.read_text().splitlines())
        require(len(set(keys)) == len(keys) == info["count"], split)
        stems[split] = keys
    checkpoints = set()
    for split in PREFIX:
        for cond in fe.CONDITIONS:
            path = export(split, cond)
            with h5py.File(path, "r") as f:
                require(sorted(f) == stems[split], f"{path} keys")
                require(f.attrs["split"] == split and f.attrs["condition"] == cond, path)
                checkpoints.add(json.loads(f.attrs["provenance"])["checkpoint_sha256"])
    require(len(checkpoints) == 1 and all(checkpoints), "SAM checkpoint")
    return stems, checkpoints.pop()


def compare_export(split, condition, keys):
    """Fresh records from the pinned evaluator. Abort on the first differing vector or hash."""
    _, specs = fe.load_finalists()
    adapters = [(cls(), specs[fid]) for cls, fid in WINNERS.values()]
    records = {}
    with h5py.File(export(split, condition), "r") as source:
        for stem in keys:
            key = PREFIX[split] + stem
            group = source[stem]
            rec = records[key] = fe.image_features(group)
            entry = H5Entry(group, key)
            for adapter, spec in adapters:
                if condition == "clean":
                    bits, margins = adapter.features(entry)
                    require(np.array_equal(margins, spec.margins(rec)), (key, spec.name, "margins"))
                else:
                    bits = adapter.encode_entry(entry)
                require(len(bits) == 5 and bits == spec.bits(rec), (key, spec.name, condition, bits))
    return records


def replay(cls, stems):
    """Actual embed and independent extract from lazy H5 views for every probe and message."""
    with ExitStack() as stack:
        sources = {}
        for cond in fe.CONDITIONS:
            sources[cond] = {}
            for split, prefix in PREFIX.items():
                f = stack.enter_context(h5py.File(export(split, cond), "r"))
                sources[cond].update({prefix + k: H5Entry(f[k], prefix + k) for k in stems[split]})
        sender, receiver = cls(sources["clean"]), cls()
        prefix_maps = sender.build_prefix_maps(sender.build_index())
        errors = dict.fromkeys(ATTACKS, 0)
        bers = {a: [] for a in ATTACKS}
        heads, distinct = [], []
        for i, bits in enumerate(CHUNKS + [string_to_binary(m) for m in MESSAGES]):
            payload = sender.embed(bits, max_window_size=5, prefix_maps=prefix_maps)
            keys, width, pad = payload
            require(width == 5 and len(keys) * width - pad == len(bits), (cls, bits, payload))
            require(receiver.extract(payload, source=sources["clean"]) == bits, (cls, bits, "clean"))
            if i < len(CHUNKS):
                heads.append(keys[0])
            else:
                distinct.append(len(set(keys)))
            for attack in ATTACKS:
                decoded = receiver.extract(payload, source=sources[attack])
                n, ber = compute_bit_errors(bits, decoded)
                if i < len(CHUNKS):
                    errors[attack] += n
                else:
                    bers[attack].append(ber)
    return heads, errors, bers, distinct


def run():
    start = time.perf_counter()
    meta, specs = fe.load_finalists()
    stems, checkpoint = verify_inputs(meta)
    workers = min(10, os.cpu_count() or 1)
    cache = {c: {} for c in fe.CONDITIONS}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        protocols = {w: pool.submit(replay, cls, stems) for w, (cls, _) in WINNERS.items()}
        jobs = {pool.submit(compare_export, s, c, stems[s]): (s, c)
                for s in reversed(PREFIX) for c in fe.CONDITIONS}
        for future in as_completed(jobs):
            split, cond = jobs[future]
            cache[cond].update(future.result())
            print(f"{split}/{cond}: {len(stems[split])} matched ({time.perf_counter()-start:.1f}s)", flush=True)
    keys = sorted(cache["clean"])
    pools = {"pooled": None, **{s: np.array([k.startswith(p) for k in keys]) for s, p in PREFIX.items()}}
    prepared = {fid: fe.precompute(spec, cache, keys) for fid, spec in specs.items()}
    rankings = {}
    for label, mask in pools.items():
        scores = {fid: fe.sel_w_prepared(prep, pool=mask)[0] for fid, prep in prepared.items()}
        rankings[label] = dict(sorted(scores.items(), key=lambda pair: (pair[1], pair[0])))
    results = {}
    for w, (_, fid) in WINNERS.items():
        heads, errors, bers, distinct = protocols[w].result()
        buckets, selected = fe.selected_heads(prepared[fid])
        require(list(buckets) == list(range(32)) and heads == [keys[i] for i in selected], (w, "heads"))
        for a in ATTACKS:
            require(errors[a] == prepared[fid].at(5)["flips"][a][selected].sum(), (w, a, "errors"))
        reference = fe.library_eval(specs[fid], cache, keys, 5, MESSAGES)
        for a in ATTACKS:
            require(np.array_equal(bers[a], reference["per_attack"][a]), (w, a, "library BER"))
        ranks = {s: list(rankings[s]).index(fid) + 1 for s in PREFIX}
        ber = float(np.mean(list(bers.values())))
        require((list(errors.values()), list(ranks.values()), round(ber, 6)) == EXPECTED[w], w)
        results[w] = {
            "id": fid, "exact_hashes_by_condition": {c: len(rows) for c, rows in cache.items()},
            "exact_hashes": sum(map(len, cache.values())), "exact_clean_margin_vectors": len(keys),
            "matched_heads": len(heads), "pooled_errors_per_160": errors,
            "pooled_errors_per_800": sum(errors.values()), "pooled_sel_at_5": sum(errors.values()) / 800,
            "split_ranks": ranks, "message_count": len(distinct), "library_ber": ber,
            "mean_within_attack_ber_variance": float(np.var(list(bers.values()), axis=1).mean()),
            "distinct_carriers_per_message_range": [min(distinct), max(distinct)],
            "message_attack_pairs_matching_reference": len(distinct) * len(ATTACKS),
        }
    return {
        "scope": "Historical TEST-A/B H5 replay, independent receiver, frozen parameters, no SAM inference",
        "sha256": {p: fe.sha256_file(p) for p in ["validation/parity.py", "quadratic_adapters.py",
                   "docs/adapter-validation/baseline.sha256", "finalists.json", "fresh_eval.py"]},
        "verified_split_pins": meta["sha256"], "exact_keys_per_condition": {s: len(stems[s]) for s in PREFIX},
        "checkpoint_sha256_from_exports": checkpoint, "results": results, "frozen_sel_at_5_in_rank_order": rankings,
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "h5py": h5py.__version__,
                        "opencv": cv2.__version__, "platform": platform.platform(), "workers": workers},
        "elapsed_seconds": round(time.perf_counter() - start, 2),
    }


if __name__ == "__main__":
    output = json.dumps(run(), indent=2, allow_nan=False) + "\n"
    (DOCS / "parity.json").write_text(output)
    print(output)
