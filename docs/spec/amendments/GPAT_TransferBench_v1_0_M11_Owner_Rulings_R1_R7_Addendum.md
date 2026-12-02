# GPAT-TransferBench v1.0 — M11 owner rulings R1–R7 (previous-work TEST stage)

Status: **OWNER_APPROVED** (2026-12-02). The machine-readable record is `configs/amendments/m11_test_owner_rulings.yaml`.
These rulings are additive: frozen spec §15/16/18, `downstream_resnet18.yaml`, the M8 evaluator contract and the M10
owner decisions take precedence.

**This record does not activate TEST (R9 inactive).** No TEST manifest read, TEST inference or TEST metric is
authorized.

| ID | Ruling | Effect |
|---|---|---|
| R1 | A_SAME_AS_VAL | TEST inference is the exact O1 VAL inference: CUDA fp16 autocast, `logits.float()`, deterministic settings, D2 preprocessing, frozen thresholds. No FP32 or BF16. |
| R2 | Bootstrap principles (below) | Spec §18 CI for ACER and AUC, per method and per detector seed |
| R3 | A_NA_FAIL_CLOSED | When APCER − BPCER never changes sign, EER is N/A with reason, raw scores are kept, and the report is blocked. No re-inference, no candidate above 1, no approximation. |
| R4 | A_INCLUDE_AS_NON_PRIMARY_DIAGNOSTIC | Frame-level AUC/EER with the frozen conventions, labelled as correlated observations. D9 is unchanged. |
| R5 | DESCRIPTIVE_CROSS_TRACK_DIAGNOSTIC_ONLY | A separate appendix gives E06b (B) and E06c (A) values per seed and their difference. No tests, no pooling, no causal wording. |
| R6 | NOT_APPLICABLE_PREVIOUS_WORK_ONLY | No paired bootstrap or Holm, and no significance claims between previous works |
| R7 | RAW_MATCHED_ONLY_CURRENT_STAGE | No quality filter and no QUALITY-MATCHED detector results. The E04 and E05 disclosures are kept. |

R8 status: the laptop internal NVMe may be evaluated as a backup destination and the backup executed if every
physical-storage gate passes. R8 is complete only once a backup manifest has been independently verified, and that
verification is recorded separately.

## R2 bootstrap protocol (fixed before any TEST access)

- **Scope.** Overall video-level ACER (at the frozen VAL threshold, never refitted) and ROC-AUC. Each detector
  seed is bootstrapped separately on its own saved TEST scores.
- **Resamples and interval.** 10,000 resamples per seed. The CI is the 95% percentile interval from
  `numpy.quantile(..., [0.025, 0.975], method="linear")`.
- **Cluster units.**
  - CASIA-FASD and MSU-MFSD: `subject_id_global`.
  - SiW-Mv2: `content_group_id`, labelled as a *proxy* for subject, because SiW-Mv2 subject identity is unavailable (owner Q-14).
- **Stratification.** Within each dataset, draw that dataset's cluster count with replacement. A cluster drawn k times
  contributes all of its videos k times. The metric is recomputed on the pooled resampled videos.
- **RNG.** Domain `gpatbench.m11.bootstrap.v1|<group>|<seed>|<metric>`. The seed is
  `int.from_bytes(sha256(domain).digest(), "big")`, and the generator is `numpy.random.Generator(numpy.random.PCG64(seed))`.
- **Draw order.** For each replicate, the datasets are taken in a fixed order (CASIA-FASD, MSU-MFSD, SiW-Mv2), with clusters
  sorted by id, and `rng.integers(0, n_d, n_d)` draws each dataset's clusters.
- **Undefined replicates.** A replicate is undefined if it lacks a class. Undefined replicates are never discarded,
  and the number of resamples is never changed. If any replicate is undefined, the CI is N/A
  (`UNDEFINED_REPLICATES:k/10000`) and that cell fails closed.
- **Missing cluster ids.** If any cluster id is missing or inconsistent, the CI is N/A (`CLUSTER_ID_UNAVAILABLE`) and the evaluation fails closed.
- **Seed aggregation.** Mean ± sample SD over the three seeds' point estimates is reported separately. Seeds are never pooled.
- **Non-TEST schema probe** (`outputs/audit/M11_PRETEST/BOOTSTRAP_SCHEMA_PROBE.json`):
  - VAL CASIA-FASD has 8 subjects and MSU-MFSD has 5; every subject holds both classes and several attack types.
  - VAL SiW-Mv2 has 249 content groups of 1–2 videos, each single-class and single-attack.
  - Cluster ids are constant within videos and disjoint across datasets.
