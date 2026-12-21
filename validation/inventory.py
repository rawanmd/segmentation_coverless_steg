"""Step 4 image eligibility. Read only local JPEGs, Git objects and provenance, never SAM results."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import struct
import subprocess
import zlib

import cv2
import h5py
import numpy as np

IMAGES = Path("dataset/imgs")
OUT = Path("docs/adapter-validation")
MIN_SIDE = 44
RADIUS = 8
# These two historical notebooks print a complete directory listing before processing.
DIRECTORY_BLOBS = {"80cdf0355413417c0184ccc0a6f6fd3d4baae102", "c42b0457cf59e66341a1549afab53aab39322999"}
INDEX_BLOBS = {"1a929b153253ebb40a04302246afc4cd46f50c79", "efccc17820abdc95c3fa5969a389ecf1e6aece8b",
               "30d4c3fb62aa5c425c4fa26028ab47e3a8064b2e"}


def git(*args):
    return subprocess.check_output(["git", *args])


def historical_h5(blob):
    """Read only filename attributes. Resolve LFS pointers from local objects without fetching."""
    if blob.startswith(b"version https://git-lfs"):
        digest = re.search(rb"oid sha256:([0-9a-f]{64})", blob)[1].decode()
        root = Path(git("rev-parse", "--git-common-dir").decode().strip())
        blob = (root / "lfs/objects" / digest[:2] / digest[2:4] / digest).read_bytes()
        if sha256(blob).hexdigest() != digest:
            raise ValueError(f"LFS digest mismatch {digest}")
    with h5py.File(io.BytesIO(blob), "r") as h:
        return {Path(g.attrs["image_path"]).name for g in h.values()}


def prior_names(train, available):
    """Audit all reachable historical index, split, H5 and notebook blobs, deduplicated by Git."""
    indexes, listed, h5_blobs = {}, {}, []
    seen, h5, references, splits = set(), set(), set(), set()
    for line in git("rev-list", "--objects", "--all").decode().splitlines():
        oid, _, path = line.partition(" ")
        if path.endswith(".json") and "inverted_index" in path:
            raw = git("cat-file", "blob", oid)
            names = {Path(row["image path"]).name for group in json.loads(raw).values() for row in group}
            indexes[oid] = {"path": path, "names": len(names), "sha256": sha256(raw).hexdigest()}
            seen.update(names)
        elif path.startswith("dataset/splits/") and path.endswith(".txt"):
            splits.update(Path(p).name for p in git("cat-file", "blob", oid).decode().splitlines())
        elif path.endswith(".h5"):
            h5.update(historical_h5(git("cat-file", "blob", oid)))
            h5_blobs.append(oid)
        elif path.endswith(".ipynb"):
            book = json.loads(git("cat-file", "blob", oid))
            if oid in DIRECTORY_BLOBS:
                text = "".join(book["cells"][20]["outputs"][0]["text"])
                listing = set(re.findall(r"[0-9]{12}\.jpg", text))
                if "image_paths: [" not in text or not train <= listing:
                    raise ValueError("Unexpected historical directory listing")
                listed[oid] = len(listing)
                book["cells"][20]["outputs"] = []
            references.update(re.findall(r"[0-9]{12}\.jpg", str(book["cells"])))
    if not INDEX_BLOBS <= indexes.keys() or listed.keys() != DIRECTORY_BLOBS:
        raise ValueError("Incomplete Git history. Need original indexes and adaptive_window notebooks.")
    split_files = {p.stem: {Path(s).name for s in p.read_text().splitlines()}
                   for p in Path("dataset/splits").glob("*.txt")}
    splits.update(*split_files.values())
    local_index = json.loads(Path("dataset/sam_inverted_index.json").read_bytes())
    seen.update(Path(row["image path"]).name for group in local_index.values() for row in group)
    # A missing row inside the historical sorted prefix may have been processed and skipped.
    gaps = {name for name in train if name <= max(seen & train)} - seen
    report = {
        "historical_indexes_by_git_blob": indexes, "historical_h5_git_blobs": sorted(h5_blobs),
        "historical_h5_unique_filenames": len(h5), "historical_split_unique_filenames": len(splits),
        "train_in_index": len(train & seen), "train_in_splits": len(train & splits),
        "train_in_both": len(train & seen & splits), "test_b_in_index": len(split_files["test_b"] & seen),
        "train_h5_or_notebook_references_outside_split_or_index": sorted((train & (h5 | references)) - (splits | seen)),
        "historical_split_index_or_h5_names_unavailable": sorted((seen | h5 | splits) - available),
        "train_index_highest_filename": max(seen & train),
        "sorted_index_prefix_gaps_excluded": sorted(gaps),
        "directory_listing_counts_by_notebook_blob": listed,
        "exposure": "All train names printed before the Mask R-CNN loop (82bb183 and 3c885e7 cells 15 and 20). "
                    "Listing alone is not an index entry. Other processing and influence on design are Unknown.",
    }
    return report, seen | splits, h5 | references | gaps


@dataclass(frozen=True)
class Image:
    path: str
    digest: str
    shape: tuple = ()
    pixels: str = ""
    phash: int = 0
    problem: str = ""


def inspect(path):
    rel = path.relative_to(IMAGES).as_posix()
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    try:
        bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) if raw else None
    except cv2.error:
        bgr = None
    if bgr is None:
        return Image(rel, digest, problem="decode_failed")
    shape = bgr.shape[:2]
    pixel_hash = sha256(struct.pack(">II", *shape))
    pixel_hash.update(bgr)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    tiny = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    ac = cv2.dct(tiny.astype(np.float64))[:8, :8].ravel()[1:]
    phash = int.from_bytes(np.packbits(ac > np.median(ac)).tobytes(), "big")
    problem = ""
    if not raw.startswith(b"\xff\xd8") or not raw.endswith(b"\xff\xd9"):
        problem = "jpeg_markers"
    elif min(shape) < MIN_SIDE:
        problem = "too_small"
    return Image(rel, digest, shape, pixel_hash.hexdigest(), phash, problem)


def duplicates(rows, candidates):
    """Exhaustive radius search, including every historical image and candidates already flagged."""
    readable = [r for r in rows if r.shape]
    hashes = np.array([r.phash for r in readable], dtype=np.uint64)
    lookup = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
    flagged, matches = set(), []
    for i, r in enumerate(readable):
        if r.path not in candidates:
            continue
        xor = hashes ^ hashes[i]
        if hasattr(np, "bitwise_count"):
            distance = np.bitwise_count(xor)
        else:  # NumPy 1.x
            distance = lookup[xor.view(np.uint8).reshape(-1, 8)].sum(axis=1)
        for j in np.flatnonzero(distance <= RADIUS):
            other = readable[j]
            if j == i or (j < i and other.path in candidates):
                continue
            flagged.update({r.path, other.path} & candidates)
            matches.append({"first": r.path, "second": other.path, "distance": int(distance[j]),
                            "same_file": r.digest == other.digest, "same_pixels": r.pixels == other.pixels})
    return flagged, matches


def metadata_audit(path, train, eligible):
    """Optional local check of a partial ZIP member. The full images array must be present."""
    raw = path.read_bytes()
    n, extra = struct.unpack_from("<HH", raw, 26)
    if raw[:4] != b"PK\x03\x04" or raw[30:30+n] != b"annotations/instances_train2017.json":
        raise ValueError("Expected COCO instances_train2017 metadata")
    part = zlib.decompressobj(-15).decompress(raw[30+n+extra:])
    start = part.index(b"[", part.index(b'"images"'))
    data, _ = json.JSONDecoder().raw_decode(part[start:].decode(errors="replace"))
    sizes = {obj["file_name"]: (obj["height"], obj["width"]) for obj in data
             if obj["file_name"] == f"{obj['id']:012d}.jpg"}
    return {"annotation_zip_prefix_sha256": sha256(raw).hexdigest(), "annotation_id_count": len(sizes),
            "train_id_matches": sum(Path(r.path).name in sizes for r in train),
            "train_id_and_size_matches": sum(sizes.get(Path(r.path).name) == r.shape for r in train),
            "eligible_id_or_size_mismatches": [r.path for r in eligible if sizes.get(Path(r.path).name) != r.shape],
            "limit": "Optional ID and dimension check only. Archive authenticity and JPEG origin are Unknown."}


def save_or_verify(manifest, report, check=False):
    """With a frozen plan only check reproducibility, including the optional metadata when supplied."""
    target = OUT / "eligible.tsv"
    summary = OUT / "inventory.json"
    if check or (OUT / "freeze.json").exists():
        expected = json.loads(summary.read_text())
        if report["metadata_audit"] == "Unknown":
            expected["metadata_audit"] = "Unknown"
        if expected != report or target.read_bytes() != manifest.encode():
            raise ValueError("Inventory differs from saved evidence")
        print("Verified existing inventory without writing")
        return
    target.write_text(manifest)
    summary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-metadata", type=Path, help="Optional local training annotation ZIP prefix")
    parser.add_argument("--check", action="store_true", help="Verify the saved evidence without writing")
    args = parser.parse_args()
    paths = sorted(p for p in IMAGES.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg"})
    train_names = {p.name for p in paths if p.parent == IMAGES / "train2017"}
    other = {p.name for p in paths if p.parent != IMAGES / "train2017"}
    if not all(re.fullmatch(r"[0-9]{12}\.jpg", p) for p in train_names):
        raise ValueError("Unexpected training filename")
    history, past, extra = prior_names(train_names, train_names | other)
    potential = train_names - past - other
    names = potential - extra
    print(f"{len(names)} candidates before content checks. Decoding {len(paths)} images.", flush=True)
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=6) as executor:
        rows = list(executor.map(inspect, paths))
    train = [r for r in rows if Path(r.path).parent == Path("train2017")]
    possible = [r for r in train if Path(r.path).name in names]
    candidates = {r.path for r in possible if not r.problem}
    flagged, matches = duplicates(rows, candidates)
    eligible = [r for r in possible if r.path in candidates and r.path not in flagged]
    # Digest checks are independent of the perceptual threshold. Exact duplicates have identical pHashes.
    jpeg_counts = Counter(r.digest for r in rows)
    pixel_counts = Counter(r.pixels for r in rows if r.pixels)
    if any(jpeg_counts[r.digest] != 1 or pixel_counts[r.pixels] != 1 for r in eligible):
        raise ValueError("Exact duplicate survived")
    manifest = "path\tsha256\n" + "".join(f"{r.path}\t{r.digest}\n" for r in eligible)
    report = {
        "scope": "Local train2017 eligibility only. No pool selection or SAM inference.",
        "versions": {"numpy": np.__version__, "opencv": cv2.__version__, "h5py": h5py.__version__},
        "inventory_code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "all_jpeg_rows_sha256": sha256("".join(f"{r.path}\t{r.digest}\n" for r in rows).encode()).hexdigest(),
        "all_local_jpegs": len(rows), "train2017": len(train), "history": history,
        "additional_shared_names": len((train_names - past) & other), "after_splits_indexes_shared": len(potential),
        "after_prior_use_checks": len(possible), "minimum_side": MIN_SIDE,
        "all_local_readability_flags": {r.path: r.problem for r in rows if r.problem},
        "candidate_readability_exclusions": Counter(r.problem for r in possible if r.problem),
        "content_checks": {
            "exact": "SHA256 of file bytes and of big-endian uint32 height,width followed by decoded BGR bytes.",
            "near": "OpenCV grayscale, INTER_AREA to 32x32, float64 DCT, top-left 8x8 AC > median. "
                    "Exclude both candidate endpoints at or below Hamming radius. Other near-duplicates are Unknown.",
            "radius_out_of_63": RADIUS, "candidates": len(candidates),
            "comparison_set": sum(bool(r.shape) for r in rows),
            "exact_file_candidates": sum(r.path in candidates and jpeg_counts[r.digest] > 1 for r in possible),
            "exact_pixel_candidates": sum(r.path in candidates and pixel_counts[r.pixels] > 1 for r in possible),
            "excluded_candidates": len(flagged), "pairs": matches,
        },
        "eligible": len(eligible), "eligible_sha256": sha256(manifest.encode()).hexdigest(),
        "metadata_audit": metadata_audit(args.train_metadata, train, eligible) if args.train_metadata else "Unknown",
    }
    if args.train_metadata and report["metadata_audit"]["eligible_id_or_size_mismatches"]:
        raise ValueError("Eligible image names or dimensions differ from annotation metadata")
    save_or_verify(manifest, report, args.check)
    print(f"{len(eligible)} eligible after excluding {len(flagged)} duplicate or near-duplicate candidates.")


if __name__ == "__main__":
    main()
