"""One-way, local-only validation v1. See docs/adapter-validation/PROTOCOL.md."""
import argparse
import csv
from datetime import datetime, timezone
from importlib import metadata
import json
import platform
from pathlib import Path
import re
import time

import h5py
import numpy as np

import fresh_eval as fe
from coverless_steg import H5Entry
from quadratic_adapters import WINNERS, quadratic_mask_field
from validation import sam
from validation.decision import METHODS, N_POOLS, SIZE, DENOMINATOR, decide
from validation.layout import contrasts
from validation.protocol import CHUNKS, MESSAGES, score_pool

DOCS = Path("docs/adapter-validation")
LOCK = DOCS / "freeze.json"
ASSIGNMENT = DOCS / "pools.tsv"
ELIGIBLE = DOCS / "eligible.tsv"
ROOT = Path("dataset/validation-v1")
SEED = 20261221
PYTHON = "3.13.15"
CORE = {"numpy": "2.5.5", "opencv-python": "5.1.0.95", "h5py": "3.16.0"}
INFERENCE = {"torch": "2.14.1+cu130", "torchvision": "0.29.1+cu130", "pillow": "12.3.0"}
SAM_COMMIT = "dca509fe793f601edb92606367a655c15ac00fdf"
PINS = [Path(x) for x in ("fresh_eval.py", "coverless_steg.py", "quadratic_adapters.py", "finalists.json",
                          "pyproject.toml", "uv.lock", "scripts/export_fresh_sam.py")]
PINS += [Path("validation", x + ".py") for x in
         ("confirm", "decision", "protocol", "layout", "dev", "inventory", "sam")]
PINS += [DOCS / x for x in ("PROTOCOL.md", "precision.json", "baseline.sha256", "inventory.json",
                             "eligible.tsv", "pools.tsv")]


def require(condition, label):
    if not condition:
        raise ValueError(label)


def save(path, obj):
    data = json.dumps(obj, allow_nan=False, indent=2, sort_keys=True) + "\n"
    with path.open("x") as f:
        f.write(data)


def assignment():
    report = json.loads((DOCS / "inventory.json").read_text())
    require(report["eligible_sha256"] == fe.sha256_file(ELIGIBLE), "Inventory mismatch")
    require(fe.sha256_file("validation/inventory.py") == report["inventory_code_sha256"], "Screening code changed")
    with ELIGIBLE.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    require(len(rows) == report["eligible"] and len(rows) >= N_POOLS * SIZE, "Insufficient eligible inputs")
    for field in ("path", "sha256"):
        require(len(set(row[field] for row in rows)) == len(rows), f"Duplicate {field}")
    for row in rows:
        require(re.fullmatch(r"train2017/\d{12}\.jpg", row["path"]) and re.fullmatch(r"[a-f0-9]{64}", row["sha256"]),
                "Invalid manifest row")
    indices = np.random.default_rng(SEED).permutation(len(rows))[:N_POOLS * SIZE]
    lines, pools = ["pool\tpath\n"], {}
    for i, group in enumerate(indices.reshape(N_POOLS, SIZE), 1):
        pool = f"p{i:02d}"
        paths = {rows[k]["path"]: rows[k]["sha256"] for k in group}
        pools[pool] = dict(sorted(paths.items()))
        lines.extend(f"{pool}\t{rel}\n" for rel in pools[pool])
    return "".join(lines), pools


def contract():
    return {"version": 1, "baseline": "79d71bbe8419f39682f62243038b2eae2c155240",
            "sha256": {str(p): fe.sha256_file(p) for p in PINS},
            "seed": SEED, "pool_count": N_POOLS, "pool_size": SIZE,
            "generator": {"model": "vit_b", "checkpoint_sha256": sam.CHECKPOINT_SHA256,
                          "sam_commit": SAM_COMMIT, "parameters": sam.GENERATOR_KWARGS, "seed": sam.SEED},
            "python": PYTHON, "core": CORE, "inference": INFERENCE,
            "conditions": sam.ATTACK_SPEC, "methods": list(METHODS), "chunks": list(CHUNKS),
            "message_bits": list(MESSAGES), "decision": "PROTOCOL.md / validation.decision.decide"}


def freeze():
    if LOCK.exists() or ASSIGNMENT.exists() or ROOT.exists():
        raise FileExistsError("Refusing to replace a freeze or freeze over an existing run")
    pins = dict(reversed(line.split()) for line in (DOCS / "baseline.sha256").read_text().splitlines())
    for p in ("coverless_steg.py", "fresh_eval.py", "finalists.json"):
        require(fe.sha256_file(p) == pins[p], p)
    for path in PINS:
        if path != ASSIGNMENT:
            require(path.is_file(), path)
    check_environment()
    text, _ = assignment()
    with ASSIGNMENT.open("x") as f:
        f.write(text)
    save(LOCK, {"frozen_utc": datetime.now(timezone.utc).isoformat(), "contract": contract()})
    print("Frozen", fe.sha256_file(LOCK))


def check_environment():
    versions = {"python": platform.python_version(), **{p: metadata.version(p) for p in CORE}}
    require(versions == {"python": PYTHON, **CORE}, ("Scoring environment mismatch", versions))


def verify():
    expected = json.loads(LOCK.read_text())["contract"]
    require(expected == contract(), "Frozen inputs, environment contract or code changed")
    check_environment()
    text, pools = assignment()
    require(ASSIGNMENT.read_text() == text, "Pool assignments changed")
    return pools


def preflight(checkpoint):
    issues = []
    for p, expected in INFERENCE.items():
        try:
            found = metadata.version(p)
        except metadata.PackageNotFoundError:
            found = "missing"
        if expected != found:
            issues.append(f"{p} expected {expected}, found {found}")
    try:
        direct = metadata.distribution("segment-anything").read_text("direct_url.json")
        if not direct or json.loads(direct).get("vcs_info", {}).get("commit_id") != SAM_COMMIT:
            issues.append("SAM commit missing or different")
    except metadata.PackageNotFoundError:
        issues.append("segment-anything missing")
    if not checkpoint.is_file():
        issues.append(f"Missing checkpoint {checkpoint}")
    elif fe.sha256_file(checkpoint) != sam.CHECKPOINT_SHA256:
        issues.append("Checkpoint SHA256 mismatch")
    try:
        import torch
        if not torch.cuda.is_available():
            issues.append("CUDA unavailable")
    except (ImportError, OSError) as exc:
        issues.append(f"Cannot initialize torch ({exc})")
    return issues


def specs():
    _, frozen = fe.load_finalists()
    result = {name: frozen.pop(fid) for name, (_, fid) in WINNERS.items()}
    result.update(frozen)
    result["Walsh"] = fe.SignSpec("Walsh", "walsh", 0., 5, "quad")
    require(set(result) == set(METHODS), "Finalist set changed")
    return {name: result[name] for name in METHODS}


def provenance():
    return {"freeze_sha256": fe.sha256_file(LOCK), "generator": contract()["generator"],
            "python": PYTHON, "versions": {**CORE, **INFERENCE}}


def first_complete():
    return next(iter(sorted(ROOT.glob("run[0-9][0-9]/complete.json"))), None)


def export(pools, checkpoint, folder):
    require(first_complete() is None, "Already have a completed run")
    require(folder.name == f"run{1 + len(list(ROOT.glob('run[0-9][0-9]'))):02d}",
            "Use the next consecutive attempt number")
    issues = preflight(checkpoint)
    require(not issues, issues)
    require(not folder.exists(), "Run directory already exists")
    ROOT.mkdir(parents=True, exist_ok=True)
    # Serialize exporters. The OS releases the advisory lock if interrupted.
    import fcntl
    with (ROOT / ".export.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(first_complete() is None, "Already have a completed run")
        folder.mkdir(exist_ok=False)
        write_pools(pools, checkpoint, folder)


def write_pools(pools, checkpoint, folder):
    generator = sam.load_generator(checkpoint)
    import torch
    device = torch.cuda.get_device_name(0)
    start = time.perf_counter()
    receipts = {}
    for pool, paths in pools.items():
        files = sam.export_pool(paths, folder / pool, pool, generator, provenance())
        receipts[pool] = {c: fe.sha256_file(p) for c, p in files.items()}
    save(folder / "complete.json", {"provenance": provenance(), "device": device, "sha256": receipts,
                                    "elapsed_seconds": time.perf_counter() - start,
                                    "bytes": sum(p.stat().st_size for p in folder.glob("*/*.h5"))})


def read_record(g, rel, digest):
    require((g.attrs["image_path"], g.attrs["sha256"]) == (rel, digest), rel)
    n = int(g.attrs["mask_count"])
    require(n >= 0 and set(g) == (sam.MASK_FIELDS if n else set()), "Mask fields disagree")
    if n:
        require(g["segmentation"].shape == (n, g.attrs["height"], g.attrs["width"]), rel)
        require(all(g[k].shape[0] == n for k in sam.MASK_FIELDS), "Mask count mismatch")
        require(all(np.isfinite(g[k][:]).all() for k in sam.MASK_FIELDS - {"segmentation"}),
                "Nonfinite mask metadata")
    rec = fe.image_features(g)
    entry = H5Entry(g)
    rec["walsh"] = contrasts(quadratic_mask_field(entry, stability_ramp=False))
    require(all(np.isfinite(v).all() for v in rec.values() if v is not None and not isinstance(v, str)),
            "Nonfinite features")
    return rec


def read_pool(folder, pool, paths, expected):
    cache = {}
    for cond, attack in sam.ATTACK_SPEC.items():
        with h5py.File(folder / pool / f"{cond}.h5", "r") as f:
            require(f.attrs["pool"] == pool and f.attrs["condition"] == cond and f.attrs["attack"] == attack
                    and json.loads(f.attrs["provenance"]) == expected, f"{pool}/{cond} metadata")
            require(set(f) == {Path(p).stem for p in paths}, f"{pool}/{cond} members")
            cache[cond] = {Path(p).stem: read_record(f[Path(p).stem], p, d) for p, d in paths.items()}
    return cache


def diagnostics(runs, name):
    """Descriptive, equally weighted pool summaries. Keep raw reports and integer counts."""
    rows = [pool[name] for pool in runs.values()]
    out = {"mean_coverage": float(np.mean([r["coverage"] for r in rows])),
           "mean_sel5": float(np.mean([r["sel5"] for r in rows])),
           "score_seconds": sum(r["score_seconds"] for r in rows)}
    for metric in ("chunks", "messages"):
        obs = [r[metric] for r in rows]
        total = sum(r["transmissions"] for r in obs)
        out[metric] = {
            "mean_pool_ber": float(np.mean([r["ber"] for r in obs])),
            "pool_variance": float(np.var([r["ber"] for r in obs], ddof=1)),
            "mean_within_attack_variance": float(np.mean([r["mean_within_attack_variance"] for r in obs])),
            "per_attack_ber": {a: float(np.mean([r["per_attack_ber"][a] for r in obs])) for a in fe.CONDITIONS[1:]},
            "failures": sum(r["failures"] for r in obs), "fallback": sum(r["fallback"] for r in obs),
            "requests": sum(r["requests"] for r in obs), "transmissions": total,
            "bits_per_carrier": sum(r["delivered_bits"] for r in obs) / total if total else None,
        }
    return out


def score(pools, folder):
    require(first_complete() == folder / "complete.json", "Require the first complete run")
    require(not (folder / "report.json").exists(), "Report already exists")
    receipt = json.loads((folder / "complete.json").read_text())
    expected = provenance()
    require(receipt["provenance"] == expected and set(receipt["sha256"]) == set(pools), "Incomplete receipt")
    # Validate all 144 digests before computing any outcomes.
    for pool in pools:
        for c in fe.CONDITIONS:
            p = folder / pool / f"{c}.h5"
            require(fe.sha256_file(p) == receipt["sha256"][pool][c], p)
    start = time.perf_counter()
    methods = specs()
    runs, errors = {}, []
    for pool, paths in pools.items():
        cache = read_pool(folder, pool, paths, expected)
        runs[pool] = {}
        row = {}
        for name, spec in methods.items():
            before = time.perf_counter()
            result = runs[pool][name] = score_pool(spec, cache, cache["clean"])
            result["score_seconds"] = time.perf_counter() - before
            row[name] = sum(result["chunks"]["per_attack_errors"].values())
            require(abs(row[name] / DENOMINATOR - result["chunks"]["ber"]) < 1e-12, "BER mismatch")
        errors.append(row)
    report = {"receipt": receipt, "pools": runs, "decision": decide(errors),
              "diagnostics": {name: diagnostics(runs, name) for name in methods},
              "score_seconds": time.perf_counter() - start}
    save(folder / "report.json", report)
    print(report["decision"]["recommendation"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["freeze", "verify", "preflight", "export", "score"])
    cli.add_argument("--checkpoint", type=Path, default=Path("sam_vit_b_01ec64.pth"))
    cli.add_argument("--run", default="run01")
    args = cli.parse_args()
    if args.action == "freeze":
        freeze()
        return
    pools = verify()
    print(f"Verified {len(pools)} pools of {SIZE}, freeze {fe.sha256_file(LOCK)}", flush=True)
    require(re.fullmatch(r"run[0-9]{2}", args.run), "Invalid run directory")
    folder = ROOT / args.run
    if args.action == "preflight":
        mismatches = [p for paths in pools.values() for p, d in paths.items()
                      if fe.sha256_file(sam.IMAGE_ROOT / p) != d]
        print("Source digest mismatches", len(mismatches), flush=True)
        require(not mismatches, "Source changed")
        issues = preflight(args.checkpoint)
        if issues:
            raise SystemExit("\n".join(issues))
    elif args.action == "export":
        export(pools, args.checkpoint, folder)
    elif args.action == "score":
        score(pools, folder)


if __name__ == "__main__":
    main()
