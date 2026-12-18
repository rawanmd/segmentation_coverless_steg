"""Shared evaluation code for the fresh-image re-evaluation (notebooks 08 and 09).

Re-expresses the 14 adapters of notebooks 02/04/05 and the 51 ablation variants of notebook 06 over a
one-pass per-image feature cache, and implements the pre-registered metrics:

* ``sel@w`` - expected attacked BER of a uniformly random ``w``-bit chunk when ``embed()`` takes the
  top-ranked carrier of each prefix bucket (whole key set = carrier pool), attacks weighted equally;
  simulation adapters (``uses_sim``) are scored leave-one-attack-out.
* per-image flip rate, bucket coverage, and the library protocol (``test_adapter_variance``).

Keys are opaque strings: they are only ever sorted (the library's bucket order), never parsed.
Feature extraction and adapter specs are copied from notebook 06 (verified bit-for-bit against the
original 04/05 classes in ``tests/test_fresh_eval.py``).
"""
from __future__ import annotations

import hashlib
import json
import string
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import cv2
import h5py
import numpy as np

from coverless_steg import IndexedStegAdapter, build_prefix_maps as base_prefix_maps, calculate_grid_means, test_adapter_variance

CONDITIONS = ("clean", "noise", "compression", "resize_jpeg", "gamma", "crop")

# Same message sets as notebooks 02/04/05/06.
MESSAGES = ["HelloWorld", "Coverless", "SAM Steg!", "Lazy Dev 42", "BitTest"]
_rng = np.random.default_rng(1)
_alphabet = list(string.ascii_letters + string.digits + " !?")
MESSAGES_40 = ["".join(_rng.choice(_alphabet, size=_rng.integers(4, 17))) for _ in range(40)]
del _rng, _alphabet


# =============================================================================================== feature cache
ZIGZAG = sorted(
    [(i, j) for i in range(8) for j in range(8) if (i, j) != (0, 0)],
    key=lambda t: (t[0] + t[1], t[0] if (t[0] + t[1]) % 2 else t[1]),
)
QUAD_VARIANTS = ("a2_ramp", "a2_noramp", "a1_ramp", "union")


def _neighbor_diffs(grid):
    return np.concatenate([(grid[:, :-1] - grid[:, 1:]).ravel(), (grid[:-1, :] - grid[1:, :]).ravel()])


def _dct_coeffs(grid32, n):
    d = cv2.dct(grid32.astype(np.float32))
    return np.array([d[i, j] for i, j in ZIGZAG[:n]], dtype=np.float64)


def image_features(g):
    """Per-image record used by every spec (``g``: one h5 group of a SAM export)."""
    h, w = int(g.attrs["height"]), int(g.attrs["width"])
    rec = {"height": h, "width": w, "mask_count": int(g.attrs.get("mask_count", 0)), "r_mean": float(g.attrs["r_mean"])}
    has = "segmentation" in g and len(g["segmentation"]) > 0
    seg = g["segmentation"][:] if has else np.zeros((0, h, w), dtype=bool)
    area_raw = g["area"][:] if has else np.zeros(0)
    bbox = g["bbox"][:] if has else np.zeros((0, 4))
    stab = g["stability_score"][:].astype(np.float64) if has else np.zeros(0)
    iou = g["predicted_iou"][:].astype(np.float64) if has else np.zeros(0)
    areas = area_raw.astype(np.float64) / (h * w)

    count = seg.sum(axis=0, dtype=np.uint16) if has else np.zeros((h, w), np.uint16)
    union = (count > 0).astype(np.uint8)
    cov = float(union.mean())

    # 02 baselines (SAMAdapter binary/count, BBoxDistance, MaskArea): continuous diffs / exact strings
    rec["sam_bin_d"] = _neighbor_diffs(calculate_grid_means(union, 16))[:32]
    rec["sam_cnt_d"] = _neighbor_diffs(calculate_grid_means(count, 16))[:32]
    if len(bbox) >= 2:
        pts = np.asarray(bbox, dtype=np.float64)[:, :2]
        rec["bbox_bits"] = "".join("0" if d <= 300.0 else "1" for d in np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])))
    else:
        rec["bbox_bits"] = ""
    rec["area_bits"] = "".join("1" if d > 0 else "0" for d in np.diff(area_raw)) if len(area_raw) >= 2 else ""

    # 04 confident-mask features (predicted_iou >= 0.95)
    keep95 = iou >= 0.95
    conf = seg[keep95].any(axis=0).astype(np.uint8) if keep95.any() else np.zeros((h, w), np.uint8)
    rec["conf4_d"] = _neighbor_diffs(calculate_grid_means(conf, 4))
    rec["conf_dct"] = _dct_coeffs(calculate_grid_means(conf, 32), 16)

    # 05 dominant-mask statistics
    if has:
        order = np.argsort(areas)[::-1]
        idx = int(np.argmax(areas))
        sa = np.sort(areas)[::-1]
        ys, _ = np.nonzero(seg[idx])
        rec.update(
            a1=float(sa[0]), a2=float(sa[1]) if len(sa) > 1 else 0.0, a3=float(sa[2]) if len(sa) > 2 else 0.0,
            stab1=float(stab[idx]), iou1=float(iou[idx]),
            stab1_o=float(stab[order[0]]), iou1_o=float(iou[order[0]]),
            stab2_o=float(stab[order[1]]) if len(order) > 1 else None,
            cy=float(ys.mean() / h) if len(ys) else 0.5, cov=cov, n_masks=len(areas),
        )
    else:
        rec.update(a1=0.0, a2=0.0, a3=0.0, stab1=0.0, iou1=0.0, stab1_o=0.0, iou1_o=0.0, stab2_o=None,
                   cy=0.5, cov=cov, n_masks=0)

    # 05 quadratic-area mask fields (+ ablation variants)
    for var in QUAD_VARIANTS:
        if var == "union":
            field = union.astype(np.float64) if has else None
        elif has:
            p = 2.0 if var.startswith("a2") else 1.0
            ramp = np.ones_like(stab) if var.endswith("noramp") else np.clip((stab - 0.95) / 0.015, 0.0, 1.0)
            wt = (areas ** p) * ramp
            tot = float(np.sum(wt))
            if tot <= 1e-12:
                field = None
            else:
                wn = wt / tot
                k = wn > 1e-4
                field = np.tensordot(wn[k], seg[k], axes=(0, 0))
        else:
            field = None
        if field is None:
            g3, g32 = np.zeros((3, 3)), np.zeros((32, 32))
        else:
            g3, g32 = calculate_grid_means(field, 3), calculate_grid_means(field, 32)
        rec[f"q3_{var}"] = _neighbor_diffs(g3)
        rec[f"qdct_{var}"] = _dct_coeffs(g32, 8)
    if has:
        a2 = areas ** 2
        safe_energy = float(np.sum(a2[(stab >= 0.965) & (iou >= 0.92)]) / (float(np.sum(a2)) + 1e-12))
        rec["quad_surv"] = safe_energy * float(np.clip(np.max(areas) / (1.0 - cov + 1e-6), 0.0, 1.0))
    else:
        rec["quad_surv"] = 0.0
    return rec


def _cache_one(args):
    cond, path, keys = args
    t0 = time.perf_counter()
    with h5py.File(path, "r") as f:
        avail = [k for k in sorted(f.keys()) if not k.startswith("temp_")]
        if keys is not None:
            wanted = set(keys)
            avail = [k for k in avail if k in wanted]
        out = {k: image_features(f[k]) for k in avail}
    return cond, out, time.perf_counter() - t0


def build_cache(paths: Mapping[str, Any], keys: Iterable[str] | None = None, verbose: bool = True,
                workers: int = 1) -> dict[str, dict[str, dict]]:
    """{condition: {h5 group key: feature record}} for every export in ``paths`` (``temp_*`` groups skipped).

    ``keys`` restricts the cache to those group keys; ``workers`` > 1 extracts conditions in parallel processes.
    """
    keys = None if keys is None else sorted(set(keys))
    jobs = [(c, str(p), keys) for c, p in paths.items()]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
            results = list(ex.map(_cache_one, jobs))
    else:
        results = [_cache_one(j) for j in jobs]
    cache = {}
    for cond, recs, dt in results:
        cache[cond] = recs
        if verbose:
            print(f"{cond:<12} {len(recs)} images cached in {dt:.1f}s")
    return cache


def attacks_of(cache: Mapping[str, Any]) -> list[str]:
    """All non-clean conditions present in the cache, in insertion order."""
    return [c for c in cache if c != "clean"]


def common_keys(cache: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Sorted keys present in every condition."""
    sets = [set(v) for v in cache.values()]
    return sorted(set.intersection(*sets)) if sets else []


# =============================================================================================== quantizers
def quantile_edges(vals, n_bits):
    n_bins = 2 ** n_bits
    if len(vals) == 0:
        return np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    sv = np.sort(np.asarray(vals, dtype=np.float64))
    if len(sv) == 1:
        return np.full(n_bins - 1, float(sv[0]))
    n = len(sv)
    cuts = [min(max(round(j * n / n_bins), 1), n - 1) for j in range(1, n_bins)]
    return np.array([0.5 * (sv[i - 1] + sv[i]) for i in cuts])


def gray_quantize(x, edges, n_bits):
    q = int(np.searchsorted(edges, x, side="right"))
    bits = format(q ^ (q >> 1), f"0{n_bits}b")
    pos = np.arange(1, 2 ** n_bits)
    margins = np.array(
        [float(np.min(np.abs(edges[(pos % (2 ** (n_bits - j))) == (2 ** (n_bits - 1 - j))] - x))) for j in range(n_bits)]
    )
    return bits, margins


def _sign_bits(v, thr):
    return "".join("1" if d > thr else "0" for d in v)


def _arr(x):
    return None if x is None else np.asarray(x, dtype=np.float64)


def _lst(x):
    return None if x is None else [float(v) for v in np.asarray(x, dtype=np.float64)]


# =============================================================================================== adapter specs
def dominant_surv(rec, scale=1.0):
    """05 `dominant_mask_info` survival factor; `scale` multiplies its hand-picked constants (0.015, 0.04, 0.05)."""
    if rec["n_masks"] == 0:
        return 0.0
    gap = rec["a1"] - rec["a2"]
    return float(np.clip(min((rec["stab1"] - 0.95) / (0.015 * scale), (rec["iou1"] - 0.88) / (0.04 * scale),
                             gap / (0.05 * scale), rec["a1"] / (1.0 - rec["cov"] + 1e-6)), 0.0, 1.0))


class Spec:
    """bits(rec) -> hash; margins(rec) -> per-bit margins used to rank carriers; fit(clean_recs) for data-fitted edges.

    rank: "none" (library default: first key in bucket), "margin" (raw per-bit margin), "dom" (margin x 05
    dominant-mask survival factor), "quad" (margin x 05 quadratic-energy survival factor), "own" (S4's own factors).
    """

    uses_sim = False
    needs_fit = False

    def __init__(self, name, rank="margin", scale=1.0):
        self.name, self.rank, self.scale = name, rank, scale
        self.ranked = rank != "none"

    def fit(self, recs):
        return self

    def bits(self, rec):
        raise NotImplementedError

    def raw_margins(self, rec):
        raise NotImplementedError

    def margins(self, rec):
        m = np.asarray(self.raw_margins(rec), dtype=np.float64)
        if self.rank == "dom":
            m = m * dominant_surv(rec, self.scale)
        elif self.rank == "quad":
            m = m * rec["quad_surv"]
        return m

    # ---- serialisation (constructor params + fitted state); ``spec_from_dict`` inverts it
    def _params(self) -> dict:
        raise NotImplementedError

    def _fitted(self) -> dict:
        return {}

    def _set_fitted(self, d: Mapping) -> None:
        pass

    def to_dict(self) -> dict:
        return {"class": type(self).__name__, "params": self._params(), "fitted": self._fitted()}

    def signature(self) -> str:
        """Identity of the (unfitted) spec, ignoring its display name."""
        p = {k: v for k, v in self._params().items() if k != "name"}
        return json.dumps({"class": type(self).__name__, **p}, sort_keys=True)

    def __repr__(self):
        return f"{type(self).__name__}({', '.join(f'{k}={v!r}' for k, v in self._params().items())})"


class SignSpec(Spec):
    """Threshold bits over a cached continuous vector (SAMAdapter, A2-A5, S3, S5)."""

    def __init__(self, name, field, thr, n=None, rank="margin", sim=False, scale=1.0):
        super().__init__(name, rank, scale)
        self.field, self.thr, self.n, self.uses_sim = field, thr, n, sim

    def _v(self, rec):
        v = rec[self.field]
        return v if self.n is None else v[: self.n]

    def bits(self, rec):
        return _sign_bits(self._v(rec), self.thr)

    def raw_margins(self, rec):
        return np.abs(self._v(rec) - self.thr)

    def _params(self):
        return dict(name=self.name, field=self.field, thr=self.thr, n=self.n, rank=self.rank, sim=self.uses_sim,
                    scale=self.scale)


class StringSpec(Spec):
    """Exact cached bitstring (BBoxDistanceAdapter, MaskAreaAdapter); never ranked."""

    def __init__(self, name, field):
        super().__init__(name, "none")
        self.field = field

    def bits(self, rec):
        return rec[self.field]

    def _params(self):
        return dict(name=self.name, field=self.field)


class GraySpec(Spec):
    """Gray-coded equal-count quantile of a scalar: S1 (cy), S2 (a1), A1 (r_mean, non-segmentation reference)."""

    needs_fit = True

    def __init__(self, name, field, n_bits=5, rank="dom", scale=1.0):
        super().__init__(name, rank, scale)
        self.field, self.n_bits, self.edges = field, n_bits, None

    def fit(self, recs):
        self.edges = quantile_edges([r[self.field] for r in recs], self.n_bits)
        return self

    def bits(self, rec):
        if self.edges is None:
            raise RuntimeError(f"{self.name} is not fitted; call .fit(recs) first")
        return gray_quantize(rec[self.field], self.edges, self.n_bits)[0]

    def raw_margins(self, rec):
        if self.edges is None:
            raise RuntimeError(f"{self.name} is not fitted; call .fit(recs) first")
        return gray_quantize(rec[self.field], self.edges, self.n_bits)[1]

    def _params(self):
        return dict(name=self.name, field=self.field, n_bits=self.n_bits, rank=self.rank, scale=self.scale)

    def _fitted(self):
        return {"edges": _lst(self.edges)}

    def _set_fitted(self, d):
        self.edges = _arr(d.get("edges"))


class Top2Spec(Spec):
    """S4: 3-bit Gray a_(1) + 2-bit conditional Gray a_(2)/a_(1); rank="own" uses S4's 1st/2nd-mask factors."""

    needs_fit = True

    def __init__(self, name, bits_a1=3, bits_r=2, rank="own", scale=1.0):
        super().__init__(name, rank, scale)
        self.b1, self.br = bits_a1, bits_r
        self.ed1, self.edr = None, None

    @staticmethod
    def _r21(rec):
        return rec["a2"] / (rec["a1"] + 1e-12) if rec["n_masks"] else 0.0

    def _survs(self, rec):
        if rec["n_masks"] == 0:
            return 0.0, 0.0
        s = self.scale
        st1 = (rec["stab1_o"] - 0.95) / (0.015 * s)
        st2 = (rec["stab2_o"] - 0.95) / (0.015 * s) if rec["stab2_o"] is not None else 0.0
        iq1 = (rec["iou1_o"] - 0.88) / (0.04 * s)
        surv1 = float(np.clip(min(st1, iq1, (rec["a1"] - rec["a2"]) / (0.05 * s), rec["a1"] / (1.0 - rec["cov"] + 1e-6)), 0, 1))
        surv2 = float(np.clip(min(surv1, st2, (rec["a2"] - rec["a3"]) / (0.025 * s)), 0, 1))
        return surv1, surv2

    def fit(self, recs):
        a1 = [r["a1"] if r["n_masks"] else 0.0 for r in recs]
        rr = [self._r21(r) for r in recs]
        self.ed1 = quantile_edges(a1, self.b1)
        bins = [int(np.searchsorted(self.ed1, x, side="right")) for x in a1]
        self.edr = [quantile_edges([rr[i] for i in range(len(rr)) if bins[i] == q], self.br) for q in range(2 ** self.b1)]
        return self

    def _parts(self, rec):
        if self.ed1 is None or self.edr is None:
            raise RuntimeError(f"{self.name} is not fitted; call .fit(recs) first")
        a1 = rec["a1"] if rec["n_masks"] else 0.0
        q1 = int(np.searchsorted(self.ed1, a1, side="right"))
        b1, m1 = gray_quantize(a1, self.ed1, self.b1)
        edr = self.edr[q1]
        br, mr = gray_quantize(self._r21(rec), edr, self.br)
        return b1 + br, m1, mr, edr

    def bits(self, rec):
        return self._parts(rec)[0]

    def raw_margins(self, rec):
        _, m1, mr, edr = self._parts(rec)
        s1 = float(np.median(np.diff(self.ed1))) if len(self.ed1) > 1 else 0.1
        sr = float(np.median(np.diff(edr))) if len(edr) > 1 else 0.2
        return np.concatenate([m1 / max(s1, 1e-9), mr / max(sr, 1e-9)])

    def margins(self, rec):
        if self.rank != "own":
            return super().margins(rec)
        surv1, surv2 = self._survs(rec)
        return self.raw_margins(rec) * np.repeat([surv1, surv2], [self.b1, self.br])

    def _params(self):
        return dict(name=self.name, bits_a1=self.b1, bits_r=self.br, rank=self.rank, scale=self.scale)

    def _fitted(self):
        return {"ed1": _lst(self.ed1), "edr": None if self.edr is None else [_lst(e) for e in self.edr]}

    def _set_fitted(self, d):
        self.ed1 = _arr(d.get("ed1"))
        self.edr = None if d.get("edr") is None else [_arr(e) for e in d["edr"]]


SPEC_CLASSES = {c.__name__: c for c in (SignSpec, StringSpec, GraySpec, Top2Spec)}


def spec_from_dict(d: Mapping) -> Spec:
    """Rebuild a spec (incl. fitted quantile edges) from ``Spec.to_dict()`` output; never refits."""
    cls = SPEC_CLASSES[d["class"]]
    p = dict(d["params"])
    if cls is Top2Spec:
        spec = Top2Spec(p.pop("name"), bits_a1=p.pop("bits_a1"), bits_r=p.pop("bits_r"), **p)
    else:
        spec = cls(**p)
    spec._set_fitted(d.get("fitted") or {})
    return spec


# =============================================================================================== registry
def make_specs():
    """The 14 adapters of notebooks 02/04/05 (notebook-06 labels -> unfitted specs)."""
    return {
        "[02] SAMAdapter(binary)": SignSpec("SAMbin", "sam_bin_d", 0.02, rank="none"),
        "[02] SAMAdapter(count)": SignSpec("SAMcnt", "sam_cnt_d", 0.02, rank="none"),
        "[02] BBoxDistanceAdapter": StringSpec("BBoxDist", "bbox_bits"),
        "[02] MaskAreaAdapter": StringSpec("MaskArea", "area_bits"),
        "[04] A1 GrayRMean (non-seg)": GraySpec("A1", "r_mean", n_bits=6, rank="margin"),
        "[04] A2 ChannelSimConfidentSAM": SignSpec("A2", "conf4_d", 0.02, rank="margin", sim=True),
        "[04] A3 ChannelSimSAM": SignSpec("A3", "sam_bin_d", 0.02, rank="margin", sim=True),
        "[04] A4 ConfidentSAM": SignSpec("A4", "conf4_d", 0.02, rank="margin"),
        "[04] A5 ConfidentSAMDCT": SignSpec("A5", "conf_dct", 0.0, rank="margin"),
        "[05] S1 DominantMaskElevationGray": GraySpec("S1", "cy"),
        "[05] S2 DominantMaskAreaGray": GraySpec("S2", "a1"),
        "[05] S3 QuadraticMaskNeighbor": SignSpec("S3", "q3_a2_ramp", 0.0, n=5, rank="quad"),
        "[05] S4 Top2MaskAreaRatioGray": Top2Spec("S4"),
        "[05] S5 QuadraticMaskDCT": SignSpec("S5", "qdct_a2_ramp", 0.0, n=5, rank="quad"),
    }


ADAPTER_IDS = {  # notebook-06 label -> stable id, hash family
    "[02] SAMAdapter(binary)": ("SAMbin", "sam_bin16"),
    "[02] SAMAdapter(count)": ("SAMcnt", "sam_cnt16"),
    "[02] BBoxDistanceAdapter": ("BBoxDist", "bbox_dist"),
    "[02] MaskAreaAdapter": ("MaskArea", "mask_area"),
    "[04] A1 GrayRMean (non-seg)": ("A1", "r_mean"),
    "[04] A2 ChannelSimConfidentSAM": ("A2", "conf4"),
    "[04] A3 ChannelSimSAM": ("A3", "sam_bin16"),
    "[04] A4 ConfidentSAM": ("A4", "conf4"),
    "[04] A5 ConfidentSAMDCT": ("A5", "conf_dct"),
    "[05] S1 DominantMaskElevationGray": ("S1", "dom_cy"),
    "[05] S2 DominantMaskAreaGray": ("S2", "dom_a1"),
    "[05] S3 QuadraticMaskNeighbor": ("S3", "quad3"),
    "[05] S4 Top2MaskAreaRatioGray": ("S4", "top2_ratio"),
    "[05] S5 QuadraticMaskDCT": ("S5", "quad_dct"),
}
NON_SEGMENTATION_FAMILIES = {"r_mean"}  # A1 reads pixel values (r_mean attr); everything else reads SAM outputs only

# notebook-06 §7 hashes: label -> (family, factory(name, rank, scale))
HASHES = {
    "SAM binary 16x16 [02]": ("sam_bin16", lambda nm, rk, sc=1.0: SignSpec(nm, "sam_bin_d", 0.02, rank=rk, scale=sc)),
    "Confident 4x4 [A4]": ("conf4", lambda nm, rk, sc=1.0: SignSpec(nm, "conf4_d", 0.02, rank=rk, scale=sc)),
    "Confident DCT [A5]": ("conf_dct", lambda nm, rk, sc=1.0: SignSpec(nm, "conf_dct", 0.0, rank=rk, scale=sc)),
    "Dominant cy [S1]": ("dom_cy", lambda nm, rk, sc=1.0: GraySpec(nm, "cy", rank=rk, scale=sc)),
    "Dominant a1 [S2]": ("dom_a1", lambda nm, rk, sc=1.0: GraySpec(nm, "a1", rank=rk, scale=sc)),
    "Quad 3x3 [S3]": ("quad3", lambda nm, rk, sc=1.0: SignSpec(nm, "q3_a2_ramp", 0.0, n=5, rank=rk, scale=sc)),
    "Top-2 ratio [S4]": ("top2_ratio", lambda nm, rk, sc=1.0: Top2Spec(nm, rank=rk, scale=sc)),
    "Quad DCT [S5]": ("quad_dct", lambda nm, rk, sc=1.0: SignSpec(nm, "qdct_a2_ramp", 0.0, n=5, rank=rk, scale=sc)),
}
RANKS = ("none", "margin", "dom", "quad", "own")


def _build_candidates():
    """The 51 notebook-06 §7 variants: {id: (label, family, factory(name) -> spec)} in notebook order."""
    out = {}
    for hn, (fam, mk) in HASHES.items():
        for rk in RANKS[:4] + (("own",) if "S4" in hn else ()):
            out[f"{fam}|{rk}"] = (f"{hn} / {rk}", fam, lambda nm, mk=mk, rk=rk: mk(nm, rk))
    for hn in ("Dominant cy [S1]", "Dominant a1 [S2]"):
        fam, mk = HASHES[hn]
        for sc in (0.5, 2.0):
            out[f"{fam}|dom|consts x{sc}"] = (f"{hn} / dom / consts x{sc}", fam, lambda nm, mk=mk, sc=sc: mk(nm, "dom", sc))
    for sc in (0.5, 2.0):
        out[f"top2_ratio|own|consts x{sc}"] = (f"Top-2 ratio [S4] / own / consts x{sc}", "top2_ratio",
                                              lambda nm, sc=sc: Top2Spec(nm, rank="own", scale=sc))
    for base, field, fam in (("Quad 3x3 [S3]", "q3", "quad3"), ("Quad DCT [S5]", "qdct", "quad_dct")):
        for var in ("a2_noramp", "a1_ramp", "union"):
            for rk in ("margin", "quad"):
                out[f"{fam}|{rk}|field={var}"] = (
                    f"{base} / {rk} / field={var}", fam,
                    lambda nm, field=field, var=var, rk=rk: SignSpec(nm, f"{field}_{var}", 0.0, n=5, rank=rk))
    return out


_CAND = _build_candidates()
CANDIDATES: dict[str, Callable[[], Spec]] = {cid: (lambda cid=cid, f=f: f(cid)) for cid, (_, _, f) in _CAND.items()}


@dataclass(frozen=True)
class Entry:
    id: str
    label: str
    family: str
    is_segmentation: bool
    uses_sim: bool
    kind: str  # "adapter" (02/04/05) or "candidate" (06 §7 variant)
    alias_of: str | None  # id of an earlier entry with an identical spec (same hash, ranking and constants)
    factory: Callable[[], Spec]

    def make(self) -> Spec:
        """Fresh, unfitted spec."""
        return self.factory()


def _build_registry():
    reg: dict[str, Entry] = {}
    seen: dict[str, str] = {}
    specs = make_specs()
    items = [(ADAPTER_IDS[lbl][0], lbl, ADAPTER_IDS[lbl][1], "adapter", (lambda lbl=lbl: make_specs()[lbl])) for lbl in specs]
    items += [(cid, lbl, fam, "candidate", CANDIDATES[cid]) for cid, (lbl, fam, _) in _CAND.items()]
    for eid, lbl, fam, kind, fac in items:
        s = fac()
        sig = s.signature()
        reg[eid] = Entry(eid, lbl, fam, fam not in NON_SEGMENTATION_FAMILIES, bool(s.uses_sim), kind, seen.get(sig), fac)
        seen.setdefault(sig, eid)
    return reg


REGISTRY: dict[str, Entry] = _build_registry()
BASELINE_ID, REFERENCE_ID = "SAMbin", "A1"


# =============================================================================================== fast selection core
def _flips(a, b, w):
    return sum(x != y for x, y in zip(a[:w], b[:w].ljust(w, "0")[:w]))


class Prepared:
    """Hash strings (all conditions) and clean ranking margins of one *fitted* spec over a fixed sorted key list.

    Everything ``sel@w`` needs is derived lazily per ``w`` as numpy arrays, so any carrier pool (subset of
    ``keys``, e.g. a CV fold or a bootstrap resample) is scored without touching the records again.
    """

    def __init__(self, spec: Spec, cache: Mapping[str, Mapping[str, dict]], keys: Sequence[str],
                 conds: Sequence[str] | None = None):
        self.spec = spec
        self.keys = sorted(keys)
        self.conds = list(cache) if conds is None else list(conds)
        if "clean" not in self.conds:
            self.conds.insert(0, "clean")
        self.attacks = [c for c in self.conds if c != "clean"]
        self.bits = {c: [spec.bits(cache[c][k]) for k in self.keys] for c in self.conds}
        clean = self.bits["clean"]
        self.clean_len = np.array([len(b) for b in clean], dtype=np.int64)
        uniq: dict[str, int] = {}
        self.hash_id = np.array([uniq.setdefault(b, len(uniq)) for b in clean], dtype=np.int64)
        self.margins = ([np.asarray(spec.margins(cache["clean"][k]), dtype=np.float64) for k in self.keys]
                        if spec.ranked else None)
        self._w: dict[int, dict] = {}
        self._index = {k: i for i, k in enumerate(self.keys)}

    def __len__(self):
        return len(self.keys)

    def indices(self, keys: Iterable[str]) -> np.ndarray:
        return np.array(sorted(self._index[k] for k in keys), dtype=np.int64)

    def at(self, w: int) -> dict:
        """Per-w arrays: eligible mask, prefix code, -min margin, flips per condition (-1 if not eligible)."""
        if w not in self._w:
            clean = self.bits["clean"]
            elig = self.clean_len >= w
            prefix = np.array([int(b[:w], 2) if e else -1 for b, e in zip(clean, elig)], dtype=np.int64)
            if self.margins is not None:
                negm = np.array([-float(np.min(m[:w])) if e else 0.0 for m, e in zip(self.margins, elig)])
            else:
                negm = np.zeros(len(clean))
            flips = {c: np.array([_flips(a, b, w) if e else -1 for a, b, e in zip(clean, self.bits[c], elig)],
                                 dtype=np.int64) for c in self.attacks}
            self._w[w] = dict(elig=elig, prefix=prefix, negm=negm, flips=flips)
        return self._w[w]


def precompute(spec: Spec, cache: Mapping[str, Mapping[str, dict]], keys: Sequence[str],
               conds: Sequence[str] | None = None) -> Prepared:
    """Hash strings + margins of a fitted ``spec`` for ``keys`` under every condition (once)."""
    return Prepared(spec, cache, keys, conds)


def _pool_idx(prep: Prepared, pool) -> np.ndarray:
    if pool is None:
        return np.arange(len(prep), dtype=np.int64)
    pool = np.asarray(pool)
    if pool.dtype == bool:
        return np.flatnonzero(pool)
    return np.unique(pool.astype(np.int64))


def selected_heads(prep: Prepared, w: int = 5, pool=None, sim: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(bucket prefix codes, selected carrier index into prep.keys) for every non-empty w-bucket of ``pool``.

    Reproduces embed() exactly: candidates of a bucket are ordered by the rank tuple
    (simulated flips if ``sim`` and the spec is ranked, -min margin over the first w bits); ties keep the library
    prefix-map order, i.e. full-hash groups in order of their first sorted key, then sorted key.
    """
    d = prep.at(w)
    idx = _pool_idx(prep, pool)
    idx = idx[d["elig"][idx]]
    if len(idx) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    pre = d["prefix"][idx]
    pos = np.arange(len(idx))
    _, first, inv = np.unique(prep.hash_id[idx], return_index=True, return_inverse=True)
    grp = first[inv]
    if prep.spec.ranked:
        negm = d["negm"][idx]
        simf = d["flips"][sim][idx] if (sim is not None and prep.spec.uses_sim) else np.zeros(len(idx), np.int64)
    else:
        negm = simf = np.zeros(len(idx))
    order = np.lexsort((pos, grp, negm, simf, pre))
    sp = pre[order]
    head = np.r_[True, sp[1:] != sp[:-1]]
    return sp[head], idx[order[head]]


def sel_from_prepared(prep: Prepared, attack: str, w: int = 5, pool=None, sim: str | None = None) -> tuple[float, float]:
    """(expected BER of a uniformly random w-bit chunk under ``attack``, bucket coverage) for carrier ``pool``."""
    buckets, heads = selected_heads(prep, w, pool, sim)
    if len(heads) == 0:
        return float("nan"), 0.0
    errs = prep.at(w)["flips"][attack][heads] / w
    return float(np.mean(errs)), len(buckets) / 2 ** w


def sel_w_prepared(prep: Prepared, w: int = 5, pool=None, attacks: Sequence[str] | None = None
                   ) -> tuple[float, dict[str, float], float]:
    """(equal-weight mean over attacks, {attack: sel}, coverage).

    Simulation specs (``uses_sim``) are scored leave-one-attack-out: for attack a, the sender ranks with the
    simulated attack b, for every b != a, and the results are averaged.
    """
    attacks = list(prep.attacks if attacks is None else attacks)
    if not attacks:
        raise ValueError("No attack conditions present")
    flips = prep.at(w)["flips"]
    if prep.spec.uses_sim and len(attacks) > 1:
        heads_by_sim = {b: selected_heads(prep, w, pool, sim=b) for b in attacks}
        cov = len(heads_by_sim[attacks[0]][0]) / 2 ** w
        per = {}
        for a in attacks:
            vals = [float(np.mean(flips[a][heads_by_sim[b][1]] / w)) if len(heads_by_sim[b][1]) else float("nan")
                    for b in attacks if b != a]
            per[a] = float(np.mean(vals))
    else:
        buckets, heads = selected_heads(prep, w, pool, None)
        cov = len(buckets) / 2 ** w
        per = {a: (float(np.mean(flips[a][heads] / w)) if len(heads) else float("nan")) for a in attacks}
    return float(np.mean(list(per.values()))), per, cov


def selected_expected_ber(spec: Spec, cache, keys, attack: str, w: int = 5, sim_cond: str | None = None):
    """(expected attacked BER, bucket coverage) of a fitted spec with ``keys`` as carrier pool (one attack).

    As in notebook 06, the simulated attack is only used by ``uses_sim`` specs.
    """
    conds = ["clean", attack] + ([sim_cond] if sim_cond and sim_cond != attack else [])
    prep = Prepared(spec, cache, keys, conds)
    return sel_from_prepared(prep, attack, w, sim=sim_cond if spec.uses_sim else None)


def sel_w(spec: Spec, cache, keys, w: int = 5, attacks: Sequence[str] | None = None):
    """(mean over attacks, {attack: sel@w}, coverage) of a fitted spec over carrier pool ``keys``."""
    attacks = attacks_of(cache) if attacks is None else list(attacks)
    return sel_w_prepared(Prepared(spec, cache, keys, ["clean", *attacks]), w, attacks=attacks)


# =============================================================================================== secondary metrics
def per_image_flip(spec: Spec, cache, keys, cond: str, w: int = 5) -> np.ndarray:
    """Per-image fraction of the first w hash bits that flip clean->cond (eligible carriers only, sorted keys)."""
    out = []
    for k in sorted(keys):
        c = spec.bits(cache["clean"][k])
        if len(c) >= w:
            out.append(_flips(c, spec.bits(cache[cond][k]), w) / w)
    return np.asarray(out)


def flip_by_key(spec: Spec, cache, keys, w: int = 5, attacks: Sequence[str] | None = None) -> dict[str, float]:
    """{key: mean over attacks of the flipped fraction of the first w bits} for eligible carriers."""
    attacks = attacks_of(cache) if attacks is None else list(attacks)
    out = {}
    for k in sorted(keys):
        c = spec.bits(cache["clean"][k])
        if len(c) >= w:
            out[k] = float(np.mean([_flips(c, spec.bits(cache[a][k]), w) / w for a in attacks]))
    return out


class CachedAdapter(IndexedStegAdapter):
    """Library-protocol adapter: encode_entry = spec.bits(cached record); same ranking as notebooks 04/05."""

    def __init__(self, source, spec, sim_source=None):
        super().__init__(source=source)
        self.spec, self.sim_source = spec, sim_source
        self._margins = {}

    def encode_entry(self, entry):
        return self.spec.bits(entry)

    def build_index(self, source=None):
        target = self.source if source is None else source
        index, self._margins, self._clean_bits = {}, {}, {}
        for key in sorted(target):
            rec = target[key]
            bits = self.spec.bits(rec)
            if bits:
                index.setdefault(bits, []).append(key)
                self._clean_bits[key] = bits
                if self.spec.ranked:
                    self._margins[key] = np.asarray(self.spec.margins(rec), dtype=np.float64)
        return index

    def build_prefix_maps(self, index):
        pmaps = base_prefix_maps(index)
        if not self.spec.ranked:
            return pmaps
        sim = {k: self.spec.bits(self.sim_source[k]) for k in self._margins} if self.sim_source is not None else {}

        def rank(k, w):
            flips = 0
            if sim:
                flips = sum(a != b for a, b in zip(self._clean_bits[k][:w], sim[k][:w].ljust(w, "0")))
            return (flips, -float(np.min(self._margins[k][:w])))

        for w, buckets in pmaps.items():
            for cands in buckets.values():
                cands.sort(key=lambda k: rank(k, w))
        return pmaps

    def embed(self, binary_msg, max_window_size=None, prefix_maps=None):
        if prefix_maps is None:
            ck = self._compute_cache_key()
            if self._prefix_maps is None or self._cache_key != ck:
                self._prefix_maps = self.build_prefix_maps(self.build_index(self.source))
                self._cache_key = ck
            prefix_maps = self._prefix_maps
        return super().embed(binary_msg, max_window_size=max_window_size, prefix_maps=prefix_maps)


def library_eval(spec: Spec, cache, keys, max_w: int | None, msgs: Sequence[str],
                 attacks: Sequence[str] | None = None) -> dict:
    """Library protocol (``test_adapter_variance``) for a fitted spec over carrier pool ``keys``; never refits.

    Returns atk (per-message attacked BER, mean over attacks), per_attack ({a: per-message BER}), atk_var (mean
    over attacks of the per-attack BER variance), var_per_attack, win / fail (clean embed stats), carriers.
    ``uses_sim`` specs: attack a is extracted after embedding with simulated attack b, averaged over b != a.
    """
    attacks = attacks_of(cache) if attacks is None else list(attacks)
    keys = sorted(keys)
    clean = {k: cache["clean"][k] for k in keys}
    sub = {a: {k: cache[a][k] for k in keys} for a in attacks}
    per_attack, var_attack, carriers, clean_stats = {}, {}, set(), None
    if spec.uses_sim and len(attacks) > 1:
        for a in attacks:
            bers, vars_ = [], []
            for b in attacks:
                if b == a:
                    continue
                rep = test_adapter_variance(CachedAdapter(clean, spec, sim_source=sub[b]), clean,
                                            {"clean": clean, a: sub[a]}, msgs, max_window_size=max_w)
                bers.append([m.ber for m in rep.conditions[a].messages])
                vars_.append(rep.conditions[a].ber_variance)
                carriers |= {k for m in rep.conditions["clean"].messages for k in m.matched_keys}
                clean_stats = clean_stats or rep.conditions["clean"]
            per_attack[a] = np.mean(np.array(bers), axis=0)
            var_attack[a] = float(np.mean(vars_))
    else:
        rep = test_adapter_variance(CachedAdapter(clean, spec), clean, {"clean": clean, **sub}, msgs,
                                    max_window_size=max_w)
        for a in attacks:
            per_attack[a] = np.array([m.ber for m in rep.conditions[a].messages])
            var_attack[a] = rep.conditions[a].ber_variance
        carriers = {k for m in rep.conditions["clean"].messages for k in m.matched_keys}
        clean_stats = rep.conditions["clean"]
    return dict(atk=np.mean([per_attack[a] for a in attacks], axis=0), per_attack=per_attack,
                atk_var=float(np.mean(list(var_attack.values()))), var_per_attack=var_attack,
                win=clean_stats.avg_window_size, fail=clean_stats.embed_failure_rate,
                clean_ber=float(clean_stats.mean_ber), carriers=carriers)


def bootstrap_ci(x, n_boot=10000, seed=0, stat=np.mean):
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    boots = stat(x[idx], axis=1)
    return float(stat(x)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


# =============================================================================================== repeated CV + finalist rule
def cv_folds(keys: Sequence[str], n_rep: int = 20, k: int = 5, seed0: int = 1000) -> list[list[list[str]]]:
    """Notebook-06 folds: for repeat r, permute the sorted keys with default_rng(seed0 + r), fold i = p[i::k]."""
    keys = sorted(keys)
    out = []
    for r in range(n_rep):
        p = np.random.default_rng(seed0 + r).permutation(np.array(keys, dtype=object))
        out.append([sorted(str(x) for x in p[i::k]) for i in range(k)])
    return out


def repeated_cv(make_spec: Callable[[], Spec], cache, keys: Sequence[str], folds, ws: Sequence[int] = (5, 6),
                attacks: Sequence[str] | None = None) -> dict:
    """Held-out sel@w for every (repeat, fold): data-fitted parts are fitted on the training folds' clean records,
    the held-out fold is the carrier pool.  Returns {w: {"mean": [F], "per_attack": {a: [F]}, "coverage": [F]}}."""
    attacks = attacks_of(cache) if attacks is None else list(attacks)
    keys = sorted(keys)
    conds = ["clean", *attacks]
    res = {w: {"mean": [], "per_attack": {a: [] for a in attacks}, "coverage": []} for w in ws}
    spec0 = make_spec()
    shared = None if spec0.needs_fit else Prepared(spec0, cache, keys, conds)
    for rep in folds:
        for f, fold in enumerate(rep):
            if shared is None:
                fold_set = set(fold)
                spec = make_spec().fit([cache["clean"][k] for k in keys if k not in fold_set])
                prep, pool = Prepared(spec, cache, fold, conds), None
            else:
                prep, pool = shared, shared.indices(fold)
            for w in ws:
                m, per, cov = sel_w_prepared(prep, w, pool, attacks)
                res[w]["mean"].append(m)
                res[w]["coverage"].append(cov)
                for a in attacks:
                    res[w]["per_attack"][a].append(per[a])
    for w in ws:
        res[w]["mean"] = np.array(res[w]["mean"])
        res[w]["coverage"] = np.array(res[w]["coverage"])
        res[w]["per_attack"] = {a: np.array(v) for a, v in res[w]["per_attack"].items()}
    return res


FINALIST_RULE = ("Top 4 segmentation-based registry entries by mean repeated-CV sel@5 (20x5-fold on DEV, all attacks "
                 "equally weighted), at most 2 per hash family, identical-spec aliases counted once; plus "
                 "SAMAdapter(binary) (baseline) and A1 GrayRMean (non-segmentation reference).")


def select_finalists(cv_sel5: Mapping[str, float], registry: Mapping[str, Entry] = REGISTRY, n_top: int = 4,
                     max_per_family: int = 2, baseline: str = BASELINE_ID, reference: str = REFERENCE_ID):
    """Apply plan §5. Returns (finalists [(id, role)], trace rows ranked by CV sel@5 with the decision per row).

    Entries are ranked by ascending CV sel@5 (NaN last; exact ties keep registry order).
    """
    order = list(registry)
    ranked = sorted(order, key=lambda i: (np.isnan(cv_sel5[i]), cv_sel5[i] if not np.isnan(cv_sel5[i]) else 0.0,
                                          order.index(i)))
    picks, fam_count, trace = [], {}, []
    for r, eid in enumerate(ranked, 1):
        e = registry[eid]
        if e.alias_of is not None:
            dec = f"skip: same spec as {e.alias_of}"
        elif not e.is_segmentation:
            dec = "skip: not segmentation-based"
        elif len(picks) >= n_top:
            dec = "-"
        elif np.isnan(cv_sel5[eid]):
            dec = "skip: no score"
        elif fam_count.get(e.family, 0) >= max_per_family:
            dec = f"skip: family cap ({e.family} already has {max_per_family})"
        else:
            picks.append(eid)
            fam_count[e.family] = fam_count.get(e.family, 0) + 1
            dec = f"FINALIST #{len(picks)}"
        trace.append(dict(rank=r, id=eid, label=e.label, family=e.family, is_segmentation=e.is_segmentation,
                          alias_of=e.alias_of, cv_sel5=float(cv_sel5[eid]), decision=dec))
    finalists = [(eid, "candidate") for eid in picks]
    if baseline not in picks:
        finalists.append((baseline, "baseline"))
    else:
        finalists[picks.index(baseline)] = (baseline, "candidate+baseline")
    finalists.append((reference, "reference"))
    return finalists, trace


# =============================================================================================== provenance / finalists.json
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_finalists(path="finalists.json") -> tuple[dict, dict[str, Spec]]:
    """(meta, {id: spec rebuilt with the FROZEN fitted parameters}); ``meta["finalists"]`` holds the records."""
    meta = json.loads(Path(path).read_text())
    specs = {f["id"]: spec_from_dict(f["spec"]) for f in meta["finalists"]}
    return meta, specs
