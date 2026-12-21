# W1 and W2 validation handoff

## Mandate and starting point

The user approved work on steps **1, 2, 4 and 5**, in that order, starting in a new chat. The goal is to identify one or two reproducible adapters for possible later research use. An inconclusive comparison or a different winner is acceptable. **Skip step 3 (literature review) and step 6 (paper preparation).** Make no novelty, state-of-the-art, undetectability or publication-readiness claims.

The completed work was a read-only review at Git revision `79d71bbe8419f39682f62243038b2eae2c155240`. Implementation and new experiments remain to be done. The earlier request to hold off applied before this handoff. Start with correctness fixes in the new chat. Preserve unrelated edits. Cite code and actual run artifacts for findings, distinguish observations from hypotheses, and use **Unknown** when evidence is insufficient.

- **W1** is `QuadraticMaskDCTNoRampAdapter`, frozen ID `quad_dct|quad|field=a2_noramp`. It omits the stability ramp from the field but still uses stability in sender ranking.
- **W2** is `QuadraticMaskDCTAdapter`, frozen ID `S5`. It includes the ramp. Both frozen configurations emit five bits.
- W1 is the provisional primary candidate and W2 is the ramp comparison. Both were historical co-winners. Keep the new decision open.

## Preserve the baseline

Start at [notebook 11](../../11_winning_adapters.ipynb), especially code cell index 3. Check [the base adapter and protocol](../../coverless_steg.py), [frozen evaluator](../../fresh_eval.py), [finalists](../../finalists.json), [DEV selection](../../08_dev_selection.ipynb), [locked test](../../09_locked_test.ipynb) and [original split manifest](../../dataset/splits/manifest.json). The checkout has a local `.venv` and existing H5 exports under `dataset/fresh/`.

Preserve the frozen evaluator, finalist file, original splits, historical test results and existing H5 files. The evaluator's SHA-256 is pinned in the finalist file. Keep revised metrics and new experiments separately versioned. The notebook runner writes back to its input and 08 writes finalists by default. Use copies or execute selected cells in memory for regression runs. Never regenerate or overwrite existing H5 files. Reserve any genuinely new exports for step 5 after the design is frozen.

## Evidence from the prior review

The previous run executed all seven notebook 11 code cells, recalculated DEV selection, reran the locked-test analysis using freshly computed feature records, and checked scoring and resampling independently. Treat these results as regression targets. Verify the updated implementation directly.

| Measurement | W1 | W2 |
|---|---:|---:|
| Test hashes matching frozen specs per adapter | 19,734/19,734 | 19,734/19,734 |
| Clean margin vectors matching exactly | 3,289/3,289 | 3,289/3,289 |
| Pooled five-bit errors | 17/800 | 26/800 |
| Errors by noise, JPEG, resize + JPEG, gamma, crop, each out of 160 | 2, 0, 10, 0, 5 | 3, 2, 14, 0, 7 |
| Pooled sel@5 | 0.02125 | 0.03250 |
| TEST-A rank and TEST-B rank of six | 2, 2 | 1, 4 |
| DEV 20 × 5-fold sel@5 | 0.073704 | 0.083601 |
| DEV BER for 32 standalone chunks per fold with fallback | 0.074475 | 0.084125 |
| Library BER across 45 messages | 0.022439 | 0.029401 |

The paired W2 minus W1 difference was +0.01125. The original percentile interval was [−0.00375, +0.02500]. The revised bias-corrected interval was [0, +0.02875]. Both included zero. The tie rule predates the run, while the bias correction came afterward. See Git commits `57e7bfa`, `8592e9b` and `717cf54`. This evidence does not establish equivalence. S1 won TEST-B with 13/800 errors.

The [full prior review](/private/tmp/winners-review.aEP54tJf/review.md) and its logs are temporary. Key files beside it include `11.log`, `09.log`, `dev/direct.log`, `resample.log`, `independent.log`, `impl/check_impl.py`, `impl/ramp.py`, `prov/history.log` and `filename-inventory.log`. If unavailable, reconstruct the checks from the baseline revision and local exports. Keep new evidence reproducible without depending on temporary caches.

## Work sequence

### 1. Implementation cleanup and regression tests

- First reproduce two failures. With TEST-A noise entry `000000000285`, index W2, disable its ramp, then embed `01101`. A stale index allowed decoding as `10010` on the same source. Changing bit count also left stale entries. Separately, building indexes A and B then constructing prefix maps from A raised `KeyError` because margins came from B.
- Fix configuration invalidation or make configuration immutable. Associate each index with its correct margins. Validate bit count, document supported dimensions, empty masks, zero weights and the fixed cutoff. Remove blanket warning suppression. Preserve the fixed five-bit behavior and stable tie order.
- Align the documented survival factor with the implementation's denominator safeguards of `1e-12` and `1e-6`. Test source formats, padding, width fallback, ties, independent receivers and direct cosine calculations. Prefer one tested implementation used by the notebook.
- Run focused tests and full frozen parity on the existing exports. Report any numerical drift before interpreting revised results. Separate maintenance changes from experimental variants.

### 2. Scientific validation on development data

Use DEV for exploratory comparisons. Audit [notebook 06](../../06_fair_reevaluation.ipynb) and the registry for reusable controls. Isolate weighting exponent, ramp, cutoff, representation, grid resolution, ranking and the two survival factors. Keep comparator inputs, pool membership, message sets and attack weights consistent. Reproduce first-key, margin-only and complete ranking comparisons. Avoid tuning on either historical test split or the future holdout.

Report the assumptions each experiment can support. A small mask can matter after normalization. The cutoff is discontinuous. A crop flipped W1's coefficient from −13.0943 to +1.8942 on `a/000000416991`. Ranking improved pooled error, yet 7 W1 and 9 W2 buckets had better observed alternatives. Define mask persistence and quantify relationships rather than promising optimality. Measure how the ramp changes fields, bucket membership and selected carriers. Distinguish a fixed 32-carrier map from the 6–19 distinct carriers used per tested message. Detectability remains unknown.

### 4. Freeze the confirmatory design before looking at outcomes

- Historical DEV and test files had no overlapping IDs or JPEG digests, yet 929 TEST-B paths appeared in a November index. Prior influence on design is unknown. Exclude past splits and historical indexes, verify readability and check content duplicates, near-duplicates and provenance. The prior filename inventory yielded **at most 13,364** local candidates. No new pools were selected.
- Four disjoint pools of 3,289 images are a proposal. Assess feasibility and precision before fixing the pool count and size. Do not treat overlapping subsamples, carrier reuse or individual bits as independent pool replications.
- Freeze data manifests, exclusion rules, code and environment versions, SAM checkpoint and generator, reference adapters, seeds, attack types and severities, ranking, metrics, failure handling, uncertainty method and winner criteria. Retain the six original finalists as comparators where applicable.
- The historical sel@5 averages occupied buckets. DEV missed 71 and 63 of 3,200 fold-bucket combinations. Proposed primary measure is actual embed/extract BER over all 32 equally weighted standalone chunks, with fallback, plus explicit failure handling. Report coverage, achieved capacity, fallback, per-attack and message BER, variance and cost. Keep the original metric for comparison.
- Distinguish superiority, practical equivalence and inconclusive evidence. If practical equivalence matters, justify the tolerance in advance. Label unconfirmed design choices as proposals. Resolve consequential choices before freezing.

### 5. Confirmatory evaluation

After freezing, generate only new, separately named exports for the eligible pools if resources and authorization permit. Keep all prior exports intact. Do not incur external costs or upload data without authorization. If SAM or compute is unavailable, complete the reproducible preparation and identify the exact blocker. Distinguish H5 replay from a live receiver test. Score all frozen methods on the same pools, report adverse results and paired differences, and apply the frozen decision rule without retuning. Deliver technical evidence and the resulting recommendation.
