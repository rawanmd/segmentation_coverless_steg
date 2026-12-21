# W1 and W2 validation

**Decision pending.** W1 and W2 reproduce their historical five-bit results. No-ramp Walsh and scaled S1 had the lowest all-chunk error on the repeated DEV folds. Keep all seven locked comparisons. No confirmatory winner or equivalence claim is supported. [Step 5](#step-5--execution-boundary) stopped at local inference preflight.

## Step 1 · Historical regression

Baseline Git revision `79d71bbe8419f39682f62243038b2eae2c155240` on `experimental-adapters`. The reference is the pinned [evaluator](../../fresh_eval.py) with [fitted specs](../../finalists.json). The [checksums](baseline.sha256) include the 21 original exports, splits, evaluator, library and selection and test notebooks. Run commands from the repository root in the existing environment.

```sh
shasum -a 256 -c docs/adapter-validation/baseline.sha256
.venv/bin/python -u -m validation.reproduce
.venv/bin/python -m pytest -q -W error tests/test_quadratic_adapters.py tests/test_validation_protocol.py
.venv/bin/python -m validation.parity
```

[Before and after](reproduction.txt) uses the [original cell from Git](../../validation/reproduce.py) with a single TEST-A noise record. The source-only memo returned W2's old index on both changes. A stale ramp sent a carrier decoding as `10010` for `01101`. After a width change it still sent width five, and the receiver padded a three-bit result to `01100`. Separately the last indexed source supplied the scores for every snapshot, causing a KeyError on disjoint keys and risking silent misranking on shared keys.

[The maintained implementation](../../quadratic_adapters.py) rebuilds explicit indexes, stores margins with each snapshot, rejects mismatched index configurations and caches the ranked prefix map by source and settings. Both single-record requests now correctly report failure because the new source configuration cannot span the message. As in the base protocol, keep cached inputs immutable. Caller-provided prefix maps bypass the cache and must match the source and settings. Ties retain full-hash group traversal order. The supported range is 1–63 integer AC positions, with only five frozen. A nonempty binary K×H×W mask stack needs H and W at least 32, consistent dimensions and one area, stability and predicted IoU per mask. Empty masks and total weight ≤ 1e−12 yield zero fields. Normalized weights ≤ 1e−4 are dropped without renormalizing. The clean-only safe-energy denominator adds 1e−12 and the uncovered-fraction denominator adds 1e−6.

[Notebook 11](../../11_winning_adapters.ipynb) now imports this module. All seven code cells compiled, cells 3 and 5 executed in memory, and recorded outputs were compared to Git and left intact. The independent [replay](../../validation/parity.py) runs the numerical checks directly. [Focused tests](focused.txt) include direct cosine sums on a non-square image, source formats, both cache changes, index ownership, ties, padding, fallback, a fresh receiver and the [separate scoring code](../../validation/protocol.py) against all six original library methods on synthetic records.

[Full historical replay](parity.json) took 427.13 seconds. Each adapter matched 19,734/19,734 test hashes, 3,289/3,289 clean margins exactly, 32/32 heads, and 225/225 message-by-attack BERs. No hash or margin drift. Aggregating integer counts instead of averaging floating point rates affects the last decimal places at about 1e−17.

| Method | Noise | JPEG | Resize + JPEG | Gamma | Crop | Total | 45-message mean BER | Rank A / B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| W1 | 2 | 0 | 10 | 0 | 5 | 17/800 | 0.022439 | 2 / 2 |
| W2 | 3 | 2 | 14 | 0 | 7 | 26/800 | 0.029401 | 1 / 4 |

Each attack has 160 requested bits. On TEST-B, S1 led with 13/800. Each five-bit map has 32 heads. A message used 6–19 distinct carriers in this replay. The test labels are historical. Prior influence on adapter design and detectability are **Unknown**. [The broader test run](regression.txt) deferred three tests writing temporary H5 fixtures until step 5.

## Step 2 · Exploratory DEV only

```sh
.venv/bin/python -m validation.dev
.venv/bin/python -m validation.layout
.venv/bin/python -m validation.persistence
```

[Control audit](controls.md) and [DEV driver](../../validation/dev.py). Every method uses the same 20 × 5 held-out pools (200 images each), sorted keys, clean-only ranking, the original five attacks weighted equally, all 32 five-bit requests and the same 45 messages. Fitted parameters use the other 800 clean images in each fold. Overlapping folds and reused carriers are descriptive, with no independent-replication claim. The full 1,000-image comparisons are separate diagnostics. S1, scaled S1 and A1 use fold-specific quantile edges.

[Scoring](../../validation/protocol.py) uses the library's actual embed/extract on cached features, with separate receiver instances. All requests start at width five and fall back as whole requests, with padding stripped on extraction. Embedding failure costs the requested length. A malformed payload, bad receiver length, missing record or failed clean round trip stops the run. Historical sel@5 averages occupied five-bit buckets. Message BER gives every message equal weight. Capacity divides successfully embedded input bits by transmitted carriers, counting repeats. No attack affects a sender decision.

### Findings

[Repeated fold results](dev.json) and [global Walsh control](layout.json). Entries below are mean all-chunk BER in percent. The 3 × 3 neighbor comparison changes both representation and resolution. Other controls vary one setting from the corresponding baseline. Ranks always use quadratic survival unless explicitly varied. Linear changes the field exponent alone.

| Control | W1 field | W2 field |
|---|---:|---:|
| First key | 13.801 | 15.208 |
| Absolute margin | 9.194 | 10.621 |
| Margin × safe energy | 8.403 | 8.430 |
| Margin × background factor | 8.329 | 10.459 |
| Complete sender, baseline | 7.448 | 8.413 |
| Linear area | 7.769 | 9.243 |
| No cutoff | 7.448 | 8.413 |
| 16 × 16 | 7.470 | 8.398 |
| 64 × 64 | 7.389 | 8.381 |
| First five horizontal differences, 32 × 32 | 25.773 | 26.686 |
| Historical neighbor differences, 3 × 3 | 10.421 | 11.729 |
| [Global Walsh contrasts](../../validation/layout.py), 32 × 32 | 6.588 | 8.029 |

Binary union scored 11.965%. Scaled S1 scored 6.690%, S1 6.885%, A1 11.801%, and SAMbin 20.133%. No-ramp Walsh had the lowest observed DEV chunk BER in these runs and 6.062% message BER. Selection on DEV can be optimistic. The cutoff produced identical aggregate rates here, despite the [discontinuity around the threshold](../../tests/test_quadratic_adapters.py#L97). The first five local differences on the large grid sample one corner. Walsh uses all cells at the same five frequency pairs. This comparison changes the contrast weights and numerical implementation together. No representation or grid is established as generally superior.

- Historical fold sel@5 was 7.3704% for W1 and 8.3601% for W2. Out of 3,200 requests W1 needed 65 four-bit and 6 three-bit fallbacks, W2 61 and 2. No failures. Useful bits per transmission averaged 4.891 and 4.903. The 45-message BERs were 6.683% and 7.874%. Crop favored W2 at 10.844% vs W1 at 11.688% for standalone chunks.
- The ramp changed 298/1,000 clean hashes. Mean absolute grid change was 0.0454 and its image-level 95th percentile was 0.1751. Both methods occupied 3,079 of the same fold-buckets and chose the same head in 2,017. Only one occupied another 108. On the full DEV pool they shared 26 of 32 heads, and W2 scored 14/800 vs W1 15/800. In hindsight 6 W1 and 8 W2 full-DEV buckets had a lower-error alternative. This is a diagnostic and cannot guide clean-only selection.
- [Persistence code](../../validation/persistence.py) and [attack counts](persistence.json) use the first largest clean mask, projected through crop or area resize (threshold 0.5), and best IoU ≥0.5 with any attacked mask. One crop removed the reference. Across the remaining repeated image–attack pairs, 1,883/1,904 with both safety thresholds and 2,660/3,095 others persisted. For safe energy ≥0.5 vs lower the counts were 1,811/1,849 and 2,732/3,150. For background multiplier 1 vs smaller they were 1,487/1,635 and 3,056/3,364, nearly identical. Before selection the W1/W2 flip rates were 8.94%/11.97% with persistence and 48.38%/36.45% without. This tracks geometric overlap, with mask size a possible confounder. Semantic identity, causality and optimal ranking remain **Unknown**.

## Step 4 · Design lock

[Inventory](inventory.json) covers 29,546 local JPEGs, including 27,633 train2017 images. The split, index and shared-name exclusions left 13,364. A gap inside the historical sorted prefix removed one more. All 13,363 remaining candidates decoded, and 31 were excluded by the duplicate screen (25 matching pairs including a byte-identical pair). The [eligible manifest](eligible.tsv) has 13,332 rows. All eligible IDs and dimensions matched the local train2017 annotation prefix. Prior directory listings included every local train2017 name. The eligible sample is concentrated above the previously indexed ID range. Generalization beyond this screened subset and absence of all prior processing are **Unknown**.

[Protocol](PROTOCOL.md) · [Precision](precision.json) · [Pool assignments](pools.tsv) · [Local freeze](freeze.json)

Freeze SHA256 is `caf360287af6645df691b0228e809cc64deb8d02e7768e130f2d8229406b7012`. The lock was written before fresh outcomes. The 24 pools of 512 share no paths or file digests, use 12,288 images, and leave 1,044 unused. All 21 paired comparisons use the same pools. [Decision code](../../validation/decision.py) requires at least 20 strict wins against each other method. A winner may differ from the original co-winners. A completed study can be inconclusive. Without an application-specific loss tolerance practical equivalence is **Unknown**.

```sh
.venv/bin/python -m validation.inventory --check
shasum -a 256 docs/adapter-validation/freeze.json
.venv/bin/python -m validation.confirm verify
```

Reconstructing exclusions requires the original Git references including historical branches, local LFS objects and the JPEG collection. The optional annotation check used a local prefix of the training annotations ZIP. Its digest is recorded in the inventory. The [verification run](inventory-check.txt) reproduced the screen without relying on that temporary copy. A repeat annotation audit can supply the same prefix with `--train-metadata`. The freeze verifies all recorded inputs needed for scoring without redoing history discovery.

## Step 5 · Execution boundary

[Preflight](preflight.txt) verified all selected source digests with zero mismatches and exited 1. [Local environment](environment.txt) is macOS arm64 without the specified CUDA runtime, SAM package, model checkpoint or project PyTorch stack. Real exports, a live receiver, actual inference cost, paired confirmatory losses and the recommendation are **Unknown**. No new dataset H5 files, uploads, paid compute or fresh adapter outcomes. All 31 [baseline integrity checks](integrity.txt) passed.

[Temporary synthetic integration test](../../tests/test_confirm_replay.py) substitutes a toy generator and a temporary image root, labels its provenance synthetic, and uses 24 two-image pools. It checks 144 exclusive H5 writes, receipt corruption rejection, all seven methods and all 21 comparisons through [the runner](../../validation/confirm.py). It does not validate real SAM, GPU determinism or deployability. All [70 tests](tests.txt) passed, including the original suite.

The frozen run requires the exact versions and checkpoint in the protocol. The export command can perform 73,728 generator calls. The following commands are for an appropriately provisioned local environment with the locked inputs. No command downloads the checkpoint or transfers images.

```sh
.venv/bin/python -m validation.confirm preflight --checkpoint sam_vit_b_01ec64.pth
.venv/bin/python -m validation.confirm export --checkpoint sam_vit_b_01ec64.pth --run run01
.venv/bin/python -m validation.confirm score --run run01
```

The first complete run owns the result. A failed incomplete export is retained. For an interrupted export only, use the next consecutive run number for export and scoring. The receipt, separate per-pool condition files and report live under `dataset/validation-v1/run01/` for the first attempt. Reported scoring time covers cached feature preparation and scoring. Per-method timers exclude shared feature extraction. All score reports describe H5 replay.
