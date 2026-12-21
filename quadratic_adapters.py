"""Five-bit W1 and W2 from notebook 11. The frozen reference stays in fresh_eval."""

from numbers import Integral

import cv2
import numpy as np

from coverless_steg import (
    IndexedStegAdapter,
    _open_source,
    build_prefix_maps as base_prefix_maps,
    calculate_grid_means,
)

# JPEG zig-zag order of the 63 AC positions of an 8x8 DCT block: (0,1), (1,0), (2,0), (1,1), (0,2), ...
ZIGZAG = sorted(
    [(i, j) for i in range(8) for j in range(8) if (i, j) != (0, 0)],
    key=lambda t: (t[0] + t[1], t[0] if (t[0] + t[1]) % 2 else t[1]),
)


def _mask_arrays(entry):
    """(seg [K,H,W] bool, normalised areas, stability, predicted_iou) or None if the image has no masks."""
    seg = entry.get("segmentation")
    if seg is None or len(seg) == 0:
        return None
    h, w = int(entry["height"]), int(entry["width"])
    seg = np.asarray(seg)
    if seg.shape != (len(seg), h, w) or min(h, w) < 32:
        raise ValueError("Expected K x H x W masks matching metadata, H and W at least 32")
    areas = np.asarray(entry["area"], dtype=np.float64) / (h * w)
    stab = np.asarray(entry["stability_score"], dtype=np.float64)
    iou = np.asarray(entry["predicted_iou"], dtype=np.float64)
    if any(v.shape != (len(seg),) for v in (areas, stab, iou)):
        raise ValueError("Expected one area, stability score and predicted IoU per mask")
    return seg, areas, stab, iou


def quadratic_mask_field(entry, grid_size=32, stability_ramp=True, arrays=None):
    """Average the weighted masks on the grid. No masks or total <= 1e-12 gives zero.

    Drop normalized weights <= 1e-4 without renormalization. Binary SAM masks
    may overlap. Both image dimensions must be >= 32 for nonempty entries.
    """
    arrays = _mask_arrays(entry) if arrays is None else arrays
    if arrays is None:
        return np.zeros((grid_size, grid_size))
    seg, areas, stab, _ = arrays
    ramp = np.clip((stab - 0.95) / 0.015, 0.0, 1.0) if stability_ramp else np.ones_like(stab)
    wt = (areas ** 2.0) * ramp
    tot = float(np.sum(wt))
    if tot <= 1e-12:
        return np.zeros((grid_size, grid_size))
    wn = wt / tot
    keep = wn > 1e-4
    return calculate_grid_means(np.tensordot(wn[keep], seg[keep], axes=(0, 0)), grid_size)


def quadratic_survival(entry, arrays=None):
    """Clean-only survival factor sigma = E_safe * B (sender-side ranking only)."""
    arrays = _mask_arrays(entry) if arrays is None else arrays
    if arrays is None:
        return 0.0
    seg, areas, stab, iou = arrays
    a2 = areas ** 2
    e_safe = float(np.sum(a2[(stab >= 0.965) & (iou >= 0.92)]) / (float(np.sum(a2)) + 1e-12))
    covered = float(seg.any(axis=0).mean())
    return e_safe * float(np.clip(np.max(areas) / (1.0 - covered + 1e-6), 0.0, 1.0))


class RankedIndex(dict):
    """Full-hash buckets with the corresponding sender scores in the same snapshot."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.margins = {}


class QuadraticMaskDCTAdapter(IndexedStegAdapter):
    """W2 (S5). The first five AC signs are frozen. Other lengths are experimental.

    Explicit indexing rebuilds the snapshot. embed caches ranked prefixes by
    source and configuration. Treat source contents as immutable while cached.
    An independent receiver needs only the configuration and received entries.
    """

    def __init__(self, source=None, n_bits=5, stability_ramp=True):
        super().__init__(source=source)
        self.n_bits = n_bits
        self.stability_ramp = stability_ramp

    @property
    def n_bits(self):
        return self._n_bits

    @n_bits.setter
    def n_bits(self, value):
        if isinstance(value, bool) or not isinstance(value, Integral) or not 1 <= value <= len(ZIGZAG):
            raise ValueError("n_bits must be an integer from 1 to 63")
        self._n_bits = int(value)

    @property
    def config(self):
        return self.n_bits, self.stability_ramp

    def _compute_cache_key(self):
        return super()._compute_cache_key(), self.config

    def coefficients(self, entry, arrays=None):
        g = quadratic_mask_field(entry, 32, self.stability_ramp, arrays)
        d = cv2.dct(g.astype(np.float32))
        return np.array([d[i, j] for i, j in ZIGZAG[: self.n_bits]], dtype=np.float64)

    def encode_entry(self, entry):
        return "".join("1" if c > 0.0 else "0" for c in self.coefficients(entry))

    def features(self, entry):
        """(bits, per-bit ranking margins) of a clean entry."""
        arrays = _mask_arrays(entry)
        c = self.coefficients(entry, arrays)
        return "".join("1" if v > 0.0 else "0" for v in c), np.abs(c) * quadratic_survival(entry, arrays)

    def build_index(self, source=None):
        index = RankedIndex(self.config)
        with _open_source(self.source if source is None else source) as (iter_entries, _, _):
            for key, entry in iter_entries():
                bits, index.margins[key] = self.features(entry)
                index.setdefault(bits, []).append(key)
        return index

    def build_prefix_maps(self, index):
        if not isinstance(index, RankedIndex) or index.config != self.config:
            raise ValueError("Expected a ranked index built with this adapter configuration")
        pmaps = base_prefix_maps(index)
        for w, buckets in pmaps.items():
            for cands in buckets.values():
                # Stable within the library's full-hash bucket traversal order.
                cands.sort(key=lambda k: -float(np.min(index.margins[k][:w])))
        return pmaps

    def embed(self, binary_msg, max_window_size=None, prefix_maps=None):
        if prefix_maps is None:
            ck = self._compute_cache_key()
            if self._prefix_maps is None or self._cache_key != ck:
                self._prefix_maps = self.build_prefix_maps(self.build_index(self.source))
                self._cache_key = ck
            prefix_maps = self._prefix_maps
        return super().embed(binary_msg, max_window_size=max_window_size, prefix_maps=prefix_maps)


class QuadraticMaskDCTNoRampAdapter(QuadraticMaskDCTAdapter):
    """W1 (= quad_dct|quad|field=a2_noramp): as W2, but every mask is weighted by a_k^2 alone (no stability ramp)."""

    def __init__(self, source=None, n_bits=5):
        super().__init__(source=source, n_bits=n_bits, stability_ramp=False)


WINNERS = {  # id -> (adapter class, frozen finalist id in finalists.json)
    "W1": (QuadraticMaskDCTNoRampAdapter, "quad_dct|quad|field=a2_noramp"),
    "W2": (QuadraticMaskDCTAdapter, "S5"),
}
