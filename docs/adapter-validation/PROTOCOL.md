# Confirmatory protocol v1

## Target and eligibility

Compare the error on a typical pool of 512 distinct images drawn like the screened local train2017 collection. Each pool yields one paired observation per method. The [inventory](inventory.json) and [screening code](../../validation/inventory.py) define eligibility. This is a new evaluation of a screened local subset. Independence from every historical activity is **Unknown**.

Use all JPEGs under dataset/imgs for checks. Only numeric 12-digit train2017 JPEGs may enter. Exclude all split and historical index members identified by repository history, earlier H5 names, the gap within the sorted indexed prefix, other local folders' names and other historical notebook image references. Two earlier notebooks printed the entire directory before processing. An enumerated path alone does not establish processing. No eligible names would remain if merely appearing in that printout disqualified an image. The historical TEST-B overlap with indexes is 929/2,000. Influence on design is **Unknown**.

Require valid JPEG markers, successful color decode and both dimensions ≥44 (even the 75% resize must support 32 cells per side). Exclude all candidate endpoints of duplicates by file bytes, dimension-tagged decoded BGR pixels or 63-bit perceptual Hamming distance ≤8 against the entire readable set. The threshold flags similar coarse layouts and prioritizes exclusions over retaining every candidate. DCT coefficients above the median of the 8×8 AC subset of a 32×32 grayscale reduction set the bits. Crops, transformed duplicates or related scenes may be missed, and unrelated images can match. The local annotation check tests IDs and dimensions only. Unverified origin, unrecorded prior use and residual duplication remain limitations.

Allocate the first 12,288 records from a NumPy default_rng permutation (seed 20261221) of the path-sorted [eligible list](eligible.tsv) to 24 successive disjoint pools of 512. Sort paths within pools. [Assignments](pools.tsv) join by path to the eligible JPEG SHA256. All unused records remain out. No substitutions, subsampling, interim comparisons, early stopping for success or post-outcome tuning.

## Why this size

[Precision calculation](precision.json) and [exact arithmetic](../../validation/decision.py) compare designs under the rule below. Four pools of 3,289 are feasible by count. Even four strict wins give a two-sided sign probability of 0.125 under equally likely signs. Twelve pools of 1,000 would require 12 wins per pair. The chosen 512 gives 16 images per bucket on average under uniform hashes, more than twice the 200-image DEV pool size. It retains a larger carrier pool than the 400-image alternative while supporting a nontrivial simultaneous interval. Performance at 3,289, in other domains and under other attack distributions will remain **Unknown**.

For 24 pools the required count is 20 strict wins for any declared pair. With independent pools and a fixed 0.8 or 0.9 chance of a strict win, binomial probabilities of meeting that criterion against one competitor are about 46% or 91%. These are design sensitivities. The actual win probability, magnitude precision in BER units and chance of beating all rivals are **Unknown**. No pooling of attacks, bit positions, chunks or overlapping subsamples as independent trials.

## Methods and data generation

Run the six fitted [finalists](../../finalists.json) without refitting, with W1 denoting quad_dct|quad|field=a2_noramp and W2 denoting S5. Include S1, scaled S1 (dom_cy|dom|consts x2.0), SAMbin and A1. A seventh comparator, Walsh, was selected on DEV. It applies [five global Walsh contrasts](../../validation/layout.py) to the no-ramp 32×32 field and uses identical quadratic sender ranking. No other DEV variant enters. A1 uses red-channel mean. All other methods use SAM outputs.

[Export code](../../validation/sam.py) and [freeze record](freeze.json) pin model, generator parameters, attacks, source hashes, seeds and version requirements. Use Python 3.13.15, NumPy 2.5.5, opencv-python 5.1.0.95 and h5py 3.16.0. Export on CUDA with torch 2.14.1+cu130, torchvision 0.29.1+cu130 and Pillow 12.3.0. Use a VCS install of [SAM at the pinned revision](https://github.com/facebookresearch/segment-anything/tree/dca509fe793f601edb92606367a655c15ac00fdf) with installation commit metadata. These are prospective pins. The historical SAM revision recorded only as git is **Unknown**. ViT-B weights must match the full SHA256 recorded in the historical H5 metadata. Check generator defaults and use deterministic algorithms, TF32 off, seed 42. Record the actual device and versions. A missing dependency, different weights, unsupported deterministic operation or unavailable compute stops export.

Decode to RGB. Generate masks once per image per condition using the same generator. Apply each transformation separately to clean RGB. Gaussian noise has zero mean and variance 0.001 on [0,1] with seed 42 + CRC32 of the basename. Use OpenCV JPEG quality 90, area resize by 0.75 followed by JPEG quality 75, gamma 0.8 with rounded uint8 values, and a centered crop retaining 90% of each dimension. Round sizes and floor top and left offsets. No transmission through a real channel is implied. Evaluation replays the resulting H5 records.

## Scoring and failure handling

[Scoring code](../../validation/protocol.py) uses a clean-only sender and a separate receiver over cached records. Preserve the frozen evaluator's full-hash grouping and stable ties. Within each prefix select the maximum minimum margin where ranked, and the first candidate where unranked. Use only clean data for ranking. Full-length hashes may exceed five bits. Limit every request to width five.

Primary loss per method per pool is actual embed/extract BER on each of the 32 standalone five-bit messages, averaged equally over requests and the five attacked conditions (800 requested bits). Start at five, step down for missing prefixes, split the entire request again at each width and strip right padding. Count every requested bit as lost on embed failure. Retain all pools. Stop the run on malformed input, missing or altered exports, unexpected exceptions, invalid receiver length or failure of an embedded payload's clean round trip. Empty SAM output is valid. Never remove a failing carrier.

Report per-pool coverage, widths, failures, useful input bits per transmitted carrier, selected heads, distinct use, attack errors and BER, occupied-only sel@5, equally weighted message BER on the pinned 45 messages, within-attack message variance, sample variance across pools, export size, and export and scoring elapsed time. Only the primary loss determines the decision. Message requests use whole-message fallback and padding. A failed message has BER 1.

## Inference and decision

For each of 21 unordered pairs, report the mean and median of the 24 paired BER differences (left minus right), wins, ties and losses. Target the population median of paired differences for the typical-pool comparison. Use the fifth and twentieth sorted differences as a two-sided simultaneous interval. The chosen lower rank j is the largest satisfying twice the binomial lower tail through j−1 under p=0.5 ≤ 0.05/21. Bonferroni controls familywise error at most 5% under independent, similarly distributed pool draws. This assumes the disjoint samples behave as draws from a common source population. A fixed finite collection alone does not guarantee that model. Ties make the sign rule conservative.

Declare a method superior in a pair only if its entire interval lies strictly on the favorable side of zero. Recommend a method only if it beats every other method. Otherwise report **Inconclusive** and list the undefeated methods descriptively. No application-specific maximum acceptable excess loss was supplied, so practical equivalence remains **Unknown**. An interval spanning zero cannot establish equivalence.

## Run boundaries

The local freeze precedes export. Check its digest against the recorded handoff and run verify before any inference. Each run gets a new directory with exclusively created files. An interrupted export is invalid. A replacement may use only the same locked inputs and design in a fresh directory before scoring. Use the first complete validated run once. Require the receipt and all 144 checksums before scoring. Keep incomplete files and logs for diagnosis. A failed or incomplete protocol yields **Unknown** for the confirmatory outcome. No external upload or paid resources are authorized.
