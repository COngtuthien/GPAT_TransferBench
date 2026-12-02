# M11 TEST evaluator contract audit (previous-work ResNet-18 stage)

Prepared 2026-12-02 on `m6-baselines` (starting HEAD `aba6909`). TEST sealed throughout: no TEST manifest row, frame,
label, count or prediction was read.

The authorities read, in order of precedence:

1. Frozen specification, `docs/spec/spec_extracted_text.txt`: §0.1, §15, §16, §18, §19, §20, §22.2.
2. `configs/frozen/downstream_resnet18.yaml` (`f117c573…`).
3. Evaluator contract `configs/amendments/m8_downstream_evaluator_contract.yaml` (`67e4b62d…`, OWNER_APPROVED), decisions D1–D14.
4. M10 owner decisions `configs/amendments/m10_resnet18_owner_decisions.yaml` (`a93a3189…`), O1–O7, and the precision pin `m10_resnet18_science_precision.yaml`.
5. Method status `outputs/audit/method_status.csv` (`fd97e7cb…`), the O7 track source.

Every rule below is applied by the evaluator through the frozen, unchanged `gpatbench/downstream/metrics.py`. Its SHA256 `c74c45c8…` is the same as in the M10 detector source binding. `m11_evaluation.py` adds validation and fail-closed handling only; it adds no metric definition.

## Rules confirmed (frozen definitions used exactly)

| Item | Frozen rule | Authority | Implementation |
|---|---|---|---|
| Frame preprocessing | PIL 256×256 RGB face; M2 SHA256 checked before decoding; resize to 224×224 BICUBIC; `to_tensor`; ImageNet Normalize | D2 RESIZE_FULL_BICUBIC | `resnet_runner.eval_transform` via `science_runner._predict` (the same path that scored VAL). The VAL replay reproduced every logit bit for bit, 24/24. |
| Inference precision | CUDA autocast float16, `logits.float()`, deterministic settings | O1 (pinned for "train and VAL") | Same policy for TEST. **R1** asks the owner to confirm this for TEST. |
| Spoof-score direction | target = `label_binary` (1 = spoof); p_frame = sigmoid(logit) = P(spoof) | D3 SPOOF_IS_ONE; spec §15 | `metrics.sigmoid`; validator requires p_frame == sigmoid(logit) |
| Video aggregation | arithmetic mean of the canonical video's frame probabilities; canonical video = (dataset, video_id) | spec §15 | `metrics.aggregate_videos` (fsum / n; refuses mixed labels or attack labels within a video) |
| Frozen VAL threshold | per seed/method, selected on VAL (min ACER, nearest 0.5, then O2 smallest); applied once to TEST; never refitted | spec §15; O2; D5 | Threshold comes from the frozen inventory as hex; `check_threshold` refuses non-float values; nothing is fitted |
| Decision | spoof iff score ≥ threshold, for frames and videos | D4 | `RULE = SPOOF_IF_SCORE_GE_THRESHOLD`; equality fixtures pass |
| APCER / BPCER / ACER | spoof videos predicted live / spoof videos; live videos predicted spoof / live videos; mean of the two | spec §16 | exact rationals from counts |
| EER | over the §15 candidates: the value where APCER = BPCER, else linear interpolation at the sign change | D7 LINEAR_INTERPOLATION | `metrics.eer_linear_interpolation`. If no sign change exists, EER is N/A and the run fails closed (**R3**). |
| ROC-AUC | exact Mann-Whitney, ties count 1/2, spoof positive | spec §16; D8 | `metrics.auc` |
| Accuracy / Balanced Accuracy | correct / all videos; 1 − ACER | spec §16 | `metrics.rates_from_counts` |
| Spoof F1-score | 2TP / (2TP + FP + FN), spoof positive | D8 SPOOF_POSITIVE | `metrics.f1_spoof` |
| TPR@FPR = 1% and 5% | max (1 − APCER) over the §15 candidates with BPCER ≤ x; x is an exact decimal; no interpolation; N/A if no candidate qualifies | D8 pin | `metrics.tpr_at_fpr`; the boundary fixture tests BPCER exactly equal to 1/100 |
| Dataset-wise ACER and AUC | per dataset (CASIA-FASD, MSU-MFSD, SiW-Mv2) at the same frozen threshold; a single-class dataset is N/A; an absent dataset is N/A ABSENT_IN_SPLIT | spec §16 | `metrics.apply_frozen_threshold` |
| Attack-macro APCER | APCER for each `attack_macro` over all spoof videos at the frozen threshold, with numerator and denominator; every macro of `attack_map_v1` is listed | spec §16 | `m11_evaluation.attack_macro_apcer`. If any spoof video lacks a valid macro, the whole table is INVALID and the run is FAIL_CLOSED. Nothing is imputed. |
| SiW-Mv2 14-type APCER | RAW_TYPE_COVERAGE_V1: all 14 tokens listed; N/A ABSENT_IN_SPLIT for a type with no videos; the whole table is N/A RAW_LABEL_COVERAGE_INVALID if coverage fails | D10 | `metrics.siw_raw_type_table` |
| ROC and DET curves | operating points at every §15 candidate (FPR = BPCER, TPR = 1 − APCER) | spec §20 fig17/fig18; D8 | `metrics.curve_points` → `curves_roc_det_points.csv` → `m11_plots` (rendered from the CSV only; DET clipped at 1e-3 and disclosed) |
| Frame-level diagnostics | APCER, BPCER, ACER, accuracy, balanced accuracy and spoof F1 for frames, at the frozen VIDEO threshold | spec §15–16; D9 VIDEO_THRESHOLD | `metrics.frame_level_rates` → T08 |
| Mean and sample SD across seeds | over exactly seeds 42/1337/2026, n − 1 denominator; N/A in any seed makes the aggregate N/A | spec §0, §18 | `metrics.seed_mean_std` via `m11_reporting.seed_stat` |
| Tracks | E06b B_NATIVE_FULL_SECONDARY is reported in its own tables, never pooled or ranked with A_FAIR_COMMON_IDENTITY_FREE; E00 is the real-only lower bound | O7; A1 | `m11_reporting` writes separate T06/T06b and T06c/T06d tables; `_assert_tracks` refuses mixing |
| Primary view | RAW-MATCHED, declared before TEST | O6 | `view = RAW_MATCHED` in every primary row |
| Disclosures | E04 CONTROLLED_ADAPTATION; E05 near-collapse (seed 1337) retained under RAW-MATCHED | M10 closure | carried in the inventory (`disclosures`) and in the DRAFT constraints |

## Not defined by existing authority (proposed; owner ruling before TEST)

- **R2: subject-level bootstrap 95% CI (spec §18).** The spec fixes 10,000 resamples of TEST subjects within each dataset. It does not fix:
  - the RNG;
  - the SiW-Mv2 resampling unit (SiW-Mv2 has no subject id; owner Q-14);
  - the CI type;
  - how the three detector seeds combine.

  The CI columns read `PENDING_OWNER_RULING` until this is ruled. A proposal is in the DRAFT.
- **R3: EER without a sign change.** The fixture oracle showed that D7 defines no EER when live videos score exactly 1.0 and APCER − BPCER stays negative up to the largest candidate. Implemented as N/A, fail closed; the report is blocked until the owner rules.
- **R4: frame-level threshold-free AUC/EER.** These are not pinned; the M8 smoke T08 layout showed them. Proposed as a non-primary diagnostic. Not computed now.
- **R5: T09 binary vs native (E06b vs E06c).** E06a is superseded. A per-seed delta could be added as a non-primary diagnostic. Not implemented.
- **R6: paired bootstrap and Holm–Bonferroni (spec §18).** These are defined for GPAT-B0 vs the baselines, so they do not apply in this stage. No "better" claims; use "numerically lower/higher".
- **R7: QUALITY-MATCHED.** No QUALITY-MATCHED detectors exist. RAW-MATCHED only (O6).
