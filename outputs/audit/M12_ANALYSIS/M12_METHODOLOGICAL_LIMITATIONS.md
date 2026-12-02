# GPAT-TransferBench v1.0 — M12 methodological limitations of the previous-work results

This document is a companion to `M12_PREVIOUS_WORK_RESULTS_REPORT.md`, and the numbers in it come from `M12_RESULT_SUMMARY_MANIFEST.json`. Every limitation listed here applies to any claim drawn from the M11 previous-work TEST evaluation (closure `01b2b98`). Most also apply to a future GPAT evaluation on the same split.

## L1. Scope of the protocol

- **The scope is within-pool.** The benchmark measures held-out generalization within a pool of CASIA-FASD, MSU-MFSD and SiW-Mv2, split 70/15/15 per dataset. It is not cross-dataset domain generalization (spec §29.5). Statements must stay within this scope.
- **One evaluator.** Only the ResNet-18 evaluator (spec §14) was run. The mandatory secondary evaluator, DINOv3 ViT-S/16 (spec §14.2), has not been executed. Spec Appendix C conditions the strongest claims on agreement across both evaluators.
- **One view.** Only the RAW-MATCHED view exists (R7). Neither QUALITY-MATCHED nor N_common has been evaluated.
- **One track.** The primary comparison is track A (identity-free, binary information budget). E06b is a separate native track. The remaining native-track baselines in spec §17 were not run: E07b is excluded by A9, and E06a is realised as the identity-free E06c under A1.

## L2. Dataset composition and sample size

| Dataset | TEST live / spoof videos | Independent units in TEST | Share of TEST videos |
|---|---|---|---|
| CASIA-FASD | 21 / 63 | 7 subjects | 84/379 |
| MSU-MFSD | 10 / 30 | 5 subjects | 40/379 |
| SiW-Mv2 | 118 / 137 | 255 content groups (subject proxy) | 255/379 |

- **The pooled metrics mostly measure SiW-Mv2.** It holds 255 of 379 videos and 118 of 149 live videos. Every live-video error in CASIA or MSU still weighs 1/149 in pooled BPCER.
- **CASIA and MSU have very few independent units** (7 and 5 TEST subjects). Their dataset-wise metrics are effectively a handful of subject-level outcomes: one MSU spoof miss moves MSU APCER by 0.0333. These datasets cannot support claims about dataset-specific behaviour.
- **Resolution.** One spoof-video error moves pooled APCER by 0.0043, and one live-video error moves BPCER by 0.0067. Per run there are 2–12 errors in total. ACER differences between methods amount to 1–6 videos.
- **Attack coverage is thin.** The attack macros have 2 (mask_2d) to 72 (print) spoof videos. The SiW-Mv2 raw types have 2–27, and six of the 14 types had no miss by any method. Attack-wise APCER is a sparse count table, not a performance profile.
- **TPR@FPR is coarse.** With 149 live videos, TPR@FPR=1% is governed by one or two live videos.

## L3. Split protocol

- **SiW-Mv2 is not subject-disjoint.** The split is by canonical video / content group (owner Q-14), because SiW-Mv2 subject identity is unavailable. The same person may therefore appear in TRAIN and TEST. SiW-Mv2 performance, which drives the pooled numbers, may be optimistic relative to a truly subject-disjoint protocol. The size of any such effect is unknown and cannot be estimated from these data.
- **The bootstrap units differ across datasets.** CASIA and MSU are bootstrapped by subject. SiW-Mv2 is bootstrapped by content group, so its 255 videos form 255 clusters. If the same subject recurs across content groups, the SiW-Mv2 intervals understate dependence and are too narrow.
- **Split seed.** The split is a single realisation (seed 20260814). Variation due to the split itself is not captured by any reported interval.

## L4. Selection, thresholds and the VAL population

- **VAL is close to saturated.** 6 of 24 runs reached VAL ACER = 0 at the selected epoch, and E00's mean VAL ACER is 0.0007. Checkpoint ties are broken by VAL AUC and threshold ties by distance to 0.5. Under saturation the threshold is set mostly by the tie-break rule, so TEST ACER partly reflects threshold placement rather than ranking quality.
- **VAL is optimistically biased** because it was used for selection. The VAL→TEST increase ranged from 0.0018 (E01: 0.0107→0.0125) to 0.0178 (E00: 0.0007→0.0185). VAL ranking is a weak predictor of TEST ranking here.
- **One threshold serves all three datasets.** A shared operating point can be badly placed for the smaller datasets.

## L5. Seeds and variance

- **Three seeds only.** The sample SD has two degrees of freedom: a reported "± SD" is itself very uncertain, and the true SD could be several times larger or smaller.
- **Confounded sources of variance.** The seed sets detector initialization, data order and the synthetic bank all at once (detector seed s uses bank seed s), and it also shifts checkpoint and threshold selection. These sources of variance cannot be separated.
- **Seed 1337.** It is the worst seed for E00, E04 and E05. Because E00 has no bank, this is evidence of a seed-level effect independent of the banks. It is not evidence of bank failure.

## L6. Bootstrap and statistical analysis

- **Intervals are per seed only.** They are 95% percentile cluster-bootstrap intervals, never pooled across seeds and never paired between methods. They describe sampling uncertainty for one detector, not for a difference between detectors.
- **Too few clusters.** With 7 and 5 clusters for CASIA and MSU, the bootstrap distribution of those strata is highly discrete. Percentile intervals near a boundary (AUC at 1.0, ACER at 0) are truncated.
- **No significance test.** No paired test, multiplicity correction or effect-size inference exists for the previous-work comparisons, because owner ruling R6 marks it NOT_APPLICABLE. The paired bootstrap with Holm–Bonferroni in spec §18 is defined only for GPAT-B0 versus the binary-track baselines.
- **Overlap is not a test.** Overlap or non-overlap of separate per-seed intervals is descriptive and must not be read as one.

## L7. Frame-level diagnostics

The 3027 frames come from 379 videos at 8 frames each. They are correlated within videos and subjects and are not independent observations (R4). Frame-level metrics are diagnostics: they add no statistical resolution and are never used for selection.

## L8. Baseline fidelity

| Group | Fidelity status (from the audited records) |
|---|---|
| E01 FAS-Aug, E02 FreqSub, E03 STDN | Re-implemented under the M6 contracts. E02 is a "controlled implementation" of the Huang et al. synthesis idea (spec §8.2). |
| E04 Physics-STD | **CONTROLLED_ADAPTATION**, not an official inference reproduction. Clipped outputs are included in RAW-MATCHED. |
| E05 PCGAN | Controlled architecture resolution with low-contrast outputs. **The seed-1337 bank near-collapse is retained (O6)**, with no quality filter. |
| E06c DSDG-BIN-IDFREE | Adapted binary, identity-free variant (A1). It is not faithful DSDG. |
| E06b DSDG-NATIVE | Native type-supervised variant on secondary track B (O7). |
| E07b/E07c DiffFAS | Excluded (A9, resource-constrained scope exclusion). |

Baseline results reflect these implementations, not the original papers. Published numbers must never be compared in the same column (spec §28).

## L9. Single population, single pass, and analyst exposure

- **Single pass.** TEST was evaluated exactly once per frozen detector. That is a strength, but it also means no estimate of evaluation variance exists beyond the seeds and the bootstrap.
- **Analyst exposure.** The results have now been seen by the analyst and the owner. That exposure is addressed in `M12_TEST_CONTAMINATION_RISK_ASSESSMENT.md`.

## L10. Analyses deliberately not performed

Per-video error overlap across methods, inspection of individual hard TEST videos, and any re-thresholding or re-scoring were **not** performed. They would add TEST-specific knowledge without an authorized purpose. As a result, the mechanisms proposed in report §3 remain untested hypotheses.
