# DEV controls from notebook 06

The audit uses zero-based cell indices in [06](../../06_fair_reevaluation.ipynb) and the pinned [evaluator](../../fresh_eval.py) at `79d71bb`. Comparing Python syntax trees after removing docstrings gave identical bodies for `image_features`, `_neighbor_diffs` and `_dct_coeffs` in cell 3 and lines 50–137. Cells 5 and 15 define 14 adapters and 51 variants. Inspecting `REGISTRY` (lines 436–545) found 65 IDs, 8 aliases and 57 distinct specifications. In particular, `quad_dct|quad` duplicates S5.

| Contrast | Reusable control | Gap or limitation |
|---|---|---|
| Ramp | W1 uses `qdct_a2_noramp` and W2 uses `qdct_a2_ramp`. Both take signs at the same five DCT positions and use `quad` ranking. | W1 still uses stability in ranking. A field change can also change the selected carriers. |
| Area exponent | `a1_ramp` vs `a2_ramp` holds the ramp fixed. | Linear area without the ramp needs a new field. Binary union discards overlapping contributions and weighting together. |
| Cutoff | Cell 3 and lines 115–122 keep normalized weights strictly above `1e-4` without renormalizing. | All weighted fields use this cutoff. Removing it requires recomputing the field. |
| Representation and resolution | S3 and S5 use the same field and ranking (lines 450–452). | S3 uses 3×3 neighbor differences and S5 uses 32×32 DCT. Compare on a shared grid and vary resolution separately. The first five differences on a 32×32 grid all lie in the first row under the historical ordering. |
| Ranking | Cell 15 and lines 488–507 include first-key, margin and complete ranking for W2. W1 has margin and complete ranking. | Add W1 first-key. The cache stores only the product of safe energy and background discount (lines 131–136). Isolate both factors from clean masks. `dom` is a different heuristic (lines 220–226). |

## Scoring boundaries

Cells 1, 12 and 13 used 500 images, two attacks and 100-image held-out pools. [DEV](../../dataset/splits/manifest.json) has 1,000 images. Use the [original fold settings and five attacks](../../finalists.json), the same 200-image pools for every method and the same 45 messages (lines 32–39 and 816–854). Fit S1, its scaled variant and A1 on each fold's 800 clean training records. Reserve their frozen all-DEV edges for external evaluation. Repeated folds reuse images.

Cell 5's `selected_expected_ber` and lines 615–674 average occupied buckets only. Score delivery of all 32 standalone chunks separately with fallback and padding ([protocol](../../coverless_steg.py#L386)). Preserve full-hash grouping before stable prefix ranking, including for longer hashes such as A1 and SAMbin. Cap the window at five. This audit inspected definitions and registry metadata only.
