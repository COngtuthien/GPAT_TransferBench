# GPAT-TransferBench v1.0 — M12 previous-work scientific results report

Status of this document: **analysis of completed, audited results; for later paper drafting**. Date 2026-12-02.

## Scope and provenance

This report re-reads the **completed, independently audited M11 previous-work TEST evaluation**:
- closure commit `01b2b98`, status `M11_PREVIOUS_WORK_TEST_EVALUATION_COMPLETED_AND_AUDITED`;
- output backup commit `0c6df42`, status `M11_TEST_OUTPUT_BACKUP_VERIFIED`.

Inputs and handling:
- **Sources.** Every number comes from the committed M11 evidence: the qualified report tables `outputs/audit/M11_TEST/report/` and the audited per-run `evaluation.json` records. Each input is hash-checked against the closure by `tools/m12_previous_work_analysis.py`.
- **Machine-readable copy.** All values are in `M12_RESULT_SUMMARY_MANIFEST.json`. The generated tables are in `M12_RESULT_TABLES.md` (Tables M12-1 … M12-9).
- **What was not done.** No inference was run and no model, checkpoint, face image or TEST manifest was opened. No new TEST metric was computed, and no hypothesis test was performed (owner ruling R6: not applicable to previous work).
- **Per-video scores.** Per-video TEST scores were **deliberately not inspected**; see the TEST-contamination assessment.

**Milestone label.** "M12" here is the project's sequential label for this analysis. In the frozen spec §25, M11 means the DINOv3 downstream and M12 means the GPAT ablations. Neither of those spec milestones has been executed.

Conventions:
- **Evaluator and view.** ResNet-18 (spec §14), RAW-MATCHED view only (R7). Video-level results are primary; frame-level results are a diagnostic only (R4).
- **Aggregation.** Values are mean ± sample SD over detector seeds 42/1337/2026.
- **Thresholds.** Each detector's threshold was frozen on VAL (minimum ACER) and applied once.

**Comparison sets:**
- **Track A, `A_FAIR_COMMON_IDENTITY_FREE`** (primary): E01 FAS-Aug, E02 Frequency Substitution, E03 STDN, E04 Physics-STD, E05 PCGAN, E06c DSDG-BIN-IDFREE.
- **E00** real-only: binary reference (lower bound in spec §17).
- **E06b** DSDG-NATIVE: `B_NATIVE_FULL_SECONDARY` (owner ruling O7). Reported separately and **never ranked with track A**. The E06b–E06c contrast is descriptive only (R5).

**Mandatory disclosures** (carried unchanged from the M11 closure):
- **E04 Physics-STD** is a **CONTROLLED_ADAPTATION**, not an official Physics-STD inference reproduction. Its clipped outputs are included under RAW-MATCHED.
- **E05 PCGAN** uses a controlled architecture resolution and produces low-contrast outputs. Its **seed-1337 bank near-collapse** is disclosed and retained under RAW-MATCHED (owner decision O6), with no quality filter.
- **E06b DSDG-NATIVE** is a secondary native track and is never pooled into the identity-free primary comparison.
- **SiW-Mv2** is split by canonical video / content group, **not by subject** (owner Q-14). Its bootstrap unit `content_group_id` is only a proxy for subject.
- **DiffFAS** (E07b/E07c) is excluded by Amendment A9 (owner resource-constrained scope exclusion).
- **DINOv3** (spec §14.2 secondary evaluator) has not been run.

## 1. TEST population and resolution of the metrics

- **Size.** 379 videos: 149 live and 230 spoof, with 3027 frames. The population is identical for all 24 runs.
- **By dataset** (live/spoof videos): CASIA-FASD 21/63 (7 subjects), MSU-MFSD 10/30 (5 subjects), SiW-Mv2 118/137 (255 content groups). SiW-Mv2 holds 255 of 379 videos and 118 of 149 live videos.
- **Resolution.** One missed spoof video changes APCER by 0.0043. One rejected live video changes BPCER by 0.0067. Through ACER these are 0.0022 and 0.0034. One discordant live/spoof pair changes AUC by 1/34270.
- **Error counts.** Every primary-metric difference below corresponds to a handful of videos. Per run, total video errors range from 2 to 12 out of 379 (Table M12-1).

## 2. Results

### 2.1 Primary video-level metrics (Table M12-1)

| Method | ACER | AUC | EER | Mean errors / 379 |
|---|---|---|---|---|
| E00 real-only | 0.0185 ± 0.0034 | 0.9981 ± 0.0010 | 0.0133 ± 0.0002 | 6.33 |
| E01 FAS-Aug | 0.0125 ± 0.0034 | 0.9997 ± 0.0003 | 0.0096 ± 0.0034 | 4.67 |
| E02 FreqSub | 0.0102 ± 0.0025 | 0.9993 ± 0.0001 | 0.0058 ± 0.0025 | 4.33 |
| E03 STDN | 0.0161 ± 0.0022 | 0.9992 ± 0.0002 | 0.0118 ± 0.0027 | 6.33 |
| E04 Physics-STD (controlled adaptation) | 0.0238 ± 0.0050 | 0.9958 ± 0.0020 | 0.0237 ± 0.0087 | 9.33 |
| E05 PCGAN | 0.0166 ± 0.0039 | 0.9986 ± 0.0004 | 0.0132 ± 0.0087 | 6.00 |
| E06c DSDG-BIN-IDFREE | 0.0092 ± 0.0016 | 0.9975 ± 0.0010 | 0.0087 ± 0.0000 | 3.67 |
| *E06b DSDG-NATIVE (secondary track)* | *0.0077 ± 0.0029* | *0.9976 ± 0.0015* | *0.0109 ± 0.0037* | *3.00* |

APCER and BPCER by group are in Table M12-1:
- E02 has a low BPCER (0.0045 ± 0.0077) with a higher APCER (0.0159 ± 0.0109).
- E04 has the highest APCER (0.0275 ± 0.0165).
- E00 has the highest BPCER (0.0268 ± 0.0134).

**Numerical observations (point estimates only):**
1. **Ordering by ACER.** Within track A, mean ACER orders E06c < E02 < E01 < E03 < E05 < E04. The full track-A spread is 0.0147, about 5.7 video errors per run (3.67 vs 9.33).
2. **Ordering by AUC.** Mean AUC orders E01 > E02 > E03 > E05 > E06c > E04, which is not the ACER order (§3.1).
3. **EER** orders E02 < E06c < E01 < E03 < E05 < E04.
4. **Compared with the real-only reference E00** (Table M12-8):
   - E01, E02 and E06c have a lower ACER than E00 at every seed (3/3).
   - E03 and E05 are lower at 2 of 3 seeds.
   - E04 is higher at all three seeds (ΔACER +0.0053, ΔAUC −0.0024, +3.00 mean errors).
   - E06c's mean ACER is below E00's (−0.0093) while its mean AUC is also below E00's (−0.0006).
5. **Consistent extremes.** E04 is last in track A by ACER at every seed, and last by mean on every video metric in Table M12-2. Its disclosure as a controlled adaptation must accompany any statement about it.

### 2.2 Secondary video-level metrics (Table M12-2)

| Metric | Highest track-A mean | Lowest track-A mean | E00 |
|---|---|---|---|
| Accuracy | E06c 0.9903 ± 0.0030 | E04 0.9754 ± 0.0066 | 0.9833 ± 0.0030 |
| Balanced accuracy | E06c 0.9908 ± 0.0016 | E04 0.9762 ± 0.0050 | 0.9815 ± 0.0034 |
| Spoof F1 | E06c 0.9920 ± 0.0026 | E04 0.9795 ± 0.0057 | 0.9863 ± 0.0025 |
| TPR@FPR=1% | E02 0.9942 ± 0.0025 | E04 0.9725 ± 0.0109 | 0.9507 ± 0.0453 |
| TPR@FPR=5% | E03 1.0000 ± 0.0000 | E04 0.9841 ± 0.0133 | 0.9957 ± 0.0000 |

**TPR@FPR is coarse at this size.** With 149 live videos, FPR = 1% admits at most one false accept (1/149 = 0.0067), and FPR = 5% admits at most seven. So TPR@FPR=1% is decided by the score of one or two live videos. E00's 0.9507 ± 0.0453 comes from a single seed: 1337 gives 0.9000, while 42 gives 0.9870 and 2026 gives 0.9652. Spoof F1 and accuracy are dominated by the spoof class (230 of 379 videos). Balanced accuracy equals 1 − ACER by construction.

### 2.3 Per-seed variability and bootstrap CIs (Table M12-3)

- **Seed-to-seed range of ACER:**
  - E06c 0.0032 (smallest) and E03 0.0042;
  - E02 0.0043 and E06b 0.0055;
  - E01 0.0063 and E00 0.0067;
  - E05 0.0077 and E04 0.0089 (largest).

  These ranges are comparable to the gaps between neighbouring methods in §2.1.
- **Rank stability across seeds.**
  - By ACER, E06c and E02 take the top two places at every seed, and E04 is last at every seed.
  - By AUC, E01 is first at every seed. E04 is last at seeds 1337 and 2026, and E06c is last at seed 42.
- **Bootstrap.** These are 95% cluster-bootstrap CIs, with 10,000 resamples per detector seed, never pooled across seeds and not paired. The units are subjects for CASIA and MSU and content groups for SiW-Mv2.
  - The intervals are wide relative to the differences. For example, E06c seed 42 has ACER 0.0077 [0.0000, 0.0190] and E00 seed 42 has 0.0156 [0.0034, 0.0307].
  - For each seed, the seven ACER intervals of E00 and track A share a common region, i.e. their intersection is non-empty.
  - For AUC at seed 1337, the intervals of E01 (lower bound 0.9995) and E04 (upper bound 0.9987) do not overlap.
- **Why overlap settles nothing.** Overlap or non-overlap of separate, unpaired, per-seed intervals is a description of uncertainty, not a test. It neither establishes nor excludes a difference, and **no statistical significance is claimed for any comparison**.

### 2.4 Dataset-wise ACER/AUC (Table M12-4)

- **CASIA-FASD** (7 subjects): ACER is 0.0000 for E00, E01, E05, E06c and E06b at every seed. It is non-zero only for E02 and E04 (one seed each, 1 missed spoof video) and for E03 (0.0106 ± 0.0046, i.e. 2/1/1 missed spoof videos). AUC is 1.0000 for every method.
- **MSU-MFSD** (5 subjects, 10 live / 30 spoof): one missed spoof video gives APCER 0.0333.
  - Every BPCER is zero except E01's (0.0667 ± 0.0577).
  - ACER runs from 0.0000 (E03) to 0.0500 ± 0.0167 (E01). E06c and E06b are 0.0278 ± 0.0096, which is about 1.67 missed spoof videos per seed.
  - MSU AUC is lowest for E04 (0.9867 ± 0.0120).
- **SiW-Mv2** (255 videos): it dominates the pooled result.
  - Lowest ACER: E06b 0.0055 ± 0.0026 (secondary track), E06c 0.0079 ± 0.0034, E02 0.0113 ± 0.0031, E01 0.0117 ± 0.0062.
  - Highest ACER: E04 0.0322 ± 0.0053 and E00 0.0218 ± 0.0044.
- **Dataset trade-offs.** E06c is numerically the lowest track-A method on SiW-Mv2 but among the highest on MSU. E03 is the reverse: 0.0000 on MSU and 0.0194 on SiW-Mv2. E01 makes no error on CASIA but has the highest MSU ACER. See §3.3.

### 2.5 Attack-wise APCER (Table M12-5) and SiW-Mv2 14 raw types (Table M12-6)

**Attack macros** (spoof-video counts: makeup 20, mask_2d 2, mask_3d 29, partial 51, print 72, replay 56):
- mask_2d has APCER 0 for every method. With n = 2 it carries almost no information.
- **makeup** has the largest spread. Summed misses over 3 seeds out of 60 range from 0 (E01, E06b) to 6 (E04).
- **replay** misses range from 0/168 (E05, E06b) to 6/168 (E04).
- **print** misses range from 3/216 to 6/216, and E06b has the most (6/216).
- **mask_3d** misses run 0–3 of 87, and **partial** 0–2 of 153.

**SiW-Mv2 raw types.** All 14 types have a valid status at every seed. The counts per type are 2–27 spoof videos.
- Misses concentrate in Makeup_Cosmetic (n = 8) and Replay (n = 15).
  - On Makeup_Cosmetic, E02, E03 and E05 each miss 3/24 and E04 misses 4/24.
  - On Replay, E04 misses 5/45.
- Six types have no miss by any method: Makeup_Impersonation, Mask_PaperMask, Mask_TransparentMask, Partial_Eye, Partial_PaperGlasses and Silicone.
- With per-type denominators of 2–27, each per-type APCER rests on 0–5 events. **Attack-type rankings are not interpretable as robust differences.**

### 2.6 Frame-level diagnostics (Table M12-7; non-primary, R4)

Frame-level ACER broadly follows the video-level ordering: E02 0.0113 ± 0.0008 is the lowest track-A value and E04 0.0319 ± 0.0062 the highest. E00's frame ACER is 0.0194 ± 0.0050.

Frame metrics are not independent observations. The 3027 frames come from 379 videos at 8 frames per video, so they are clustered within videos and subjects and give no extra statistical resolution.

Video-level ACER can be lower than frame-level ACER: E06c is 0.0092 at video level and 0.0151 at frame level. Averaging frame probabilities within a video can absorb isolated frame errors.

### 2.7 VAL vs TEST (Table M12-9)

- **VAL is close to saturated.** 6 of 24 runs reached VAL ACER = 0 at the selected epoch (two each for E00, E03 and E06c). E00's mean VAL ACER is 0.0007, against a TEST ACER of 0.0185.
- **The VAL→TEST increase varies by method.** E01 rises only from 0.0107 to 0.0125, whereas E03 rises from 0.0018 to 0.0161. VAL ranking is therefore a weak predictor of TEST ranking in these data. This is descriptive: VAL was used for selection and is optimistically biased by construction.

### 2.8 Cross-track (E06b vs E06c; descriptive only, R5)

E06b ACER 0.0077 ± 0.0029 vs E06c 0.0092 ± 0.0016; AUC 0.9976 ± 0.0015 vs 0.9975 ± 0.0010; mean errors 3.00 vs 3.67. E06b differs from E06c in supervision (type labels), identity handling and track definition at the same time. The contrast **is not a controlled estimate of native vs binary supervision** and is not part of any primary comparison.

## 3. Scientific interpretation

The aim here is mechanisms that **can** produce the observed patterns. None of them is established by these data, and none is asserted as the cause.

### 3.1 Lower ACER but lower AUC (E06c vs E01, E02, E03, E05; E02 vs E01)

ACER scores one operating point: the frozen VAL threshold applied once. AUC scores the ranking of all 149 × 230 = 34270 live/spoof pairs at every threshold.

A detector can make few errors at its threshold yet misorder many pairs. That happens if a small number of videos lie far on the wrong side of the score distribution:
- a single live video scored above 100 spoof videos creates 100 discordant pairs, but only one BPCER error.

Expressed as discordant-pair equivalents ((1 − AUC) × 34270), E06c has 112, 99 and 48 at seeds 42/1337/2026, while making only 3, 3 and 5 threshold errors. E01 has 3, 5 and 23 discordant-pair equivalents with 3, 4 and 7 errors.

So AUC is sensitive to tail outliers that ACER ignores, and ACER is sensitive to where the threshold falls, which AUC ignores. Whether E06c's discordance comes from a few extreme videos was **deliberately not examined**, because it would need per-video TEST scores (contamination assessment §3).

### 3.2 Better at the frozen threshold, worse across thresholds

The threshold is chosen on VAL by minimum ACER, with ties broken by closeness to 0.5. Checkpoints are chosen by minimum VAL ACER, with ties broken by VAL AUC.

When VAL is saturated (6/24 runs at VAL ACER = 0), every threshold inside the zero-error VAL interval ties. The chosen value is then set by the tie-break rule, not by the data. How well that threshold transfers to TEST is partly a matter of calibration, and partly chance with respect to TEST.

A method can therefore get a favourable TEST ACER through threshold placement while its threshold-free metrics (AUC, EER) are no better, and the opposite can also happen. The two views measure different things, and both are reported.

### 3.3 Improvement on one dataset, degradation on another

These mechanisms can produce a dataset trade-off; none of them is shown to be the cause here:
1. **Shared threshold.** One threshold is shared across three datasets whose score distributions may differ. A threshold that suits the pooled population, which is 67% SiW-Mv2, can be badly placed for MSU or CASIA.
2. **Very small datasets.** MSU (5 test subjects) and CASIA (7) are so small that one or two videos, possibly correlated within one subject, decide the dataset ACER.
3. **Synthetic-bank mismatch.** A bank's synthetic spoof style may resemble one dataset's attacks more than another's.

### 3.4 High mean performance with seed instability

These sources of variation all move together with the seed and cannot be separated:
- the seed sets detector initialisation and data order;
- it also selects the bank, since detector seed s uses bank seed s;
- checkpoint and threshold selection on a saturated VAL add further variation.

With three seeds, the sample SD has two degrees of freedom and is itself very imprecise.

**Seed 1337 example.** E04, E05 and E00 all have their worst ACER at seed 1337. E00 trains on no synthetic data, so a seed-1337 effect cannot be attributed to the banks alone. In particular, the E05 seed-1337 result must **not** be attributed to the disclosed E05 seed-1337 bank near-collapse: the two are confounded with the detector seed.

### 3.5 What the data can and cannot support

**1. Numerical differences**, which may be reported as point estimates:
- the mean orderings in §2.1–§2.6;
- E04 last at every seed by ACER;
- E01, E02 and E06c below E00 by ACER at every seed.

**2. Statistical uncertainty**, which must accompany every comparison:
- Differences of 1–3 video errors lie inside the per-seed bootstrap intervals.
- The intervals are unpaired, per-seed, and based on 7 and 5 clusters for CASIA and MSU.
- No authorized test exists for the previous-work comparisons (R6), so no difference is called significant.
- Per spec §18, a favourable mean with inconclusive uncertainty is described as "numerically lower/higher".

**3. Methodological limitations**: see `M12_METHODOLOGICAL_LIMITATIONS.md`. The main ones are SiW-Mv2's non-subject-disjoint split, very few CASIA and MSU subjects, a saturated VAL, three seeds, a single evaluator and the RAW-MATCHED view only.

**4. Hypotheses that cannot be established from these data:**
- that any synthetic family *causes* better FAS generalization;
- that a frequency-domain mechanism (E02) or identity-free generative modelling (E06c) is the reason for low ACER;
- that type supervision helps (E06b vs E06c);
- that the E05 near-collapse or the E04 adaptation explains their results;
- any claim about other evaluators (DINOv3), other views (QUALITY-MATCHED) or other populations (cross-dataset).

## 4. Statement for later paper drafting (scope-limited)

Suggested text:

> On a pooled, subject-disjoint (SiW-Mv2: content-group-disjoint) 15% TEST split of 379 videos, with a frozen ResNet-18 evaluator, VAL-frozen thresholds and three seeds, adding the synthetic banks of FAS-Aug, Frequency Substitution or identity-free DSDG yields numerically lower mean video ACER than the real-only detector at every seed (E01 0.0125, E02 0.0102, E06c 0.0092 vs E00 0.0185). The controlled Physics-STD adaptation yields numerically higher error (0.0238). Relative to the real-only detector, the mean differences correspond to about 1.7–3 video errors per run, the per-seed 95% cluster-bootstrap intervals overlap, and no significance test was performed.

Any stronger wording needs a pre-registered paired analysis. Spec §18 defines one for GPAT-B0 vs each baseline.
