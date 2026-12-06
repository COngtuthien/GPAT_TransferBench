# GPAT Research Phase 3A + 3B: Frequency-Domain, Wavelet and Constrained-Residual Investigation on the Eligible TRAIN Population

<span class="label">POST_TEST_EXPLORATORY_TRAIN_ONLY</span>

**Status of this document.** This is an exploratory research report. It changes no frozen GPAT decision. It activates neither `gpat_m12_design_freeze.DRAFT.yaml` nor `gpat_future_evaluation_authority.DRAFT.yaml`.

Every result was computed on the eligible TRAIN population, or on synthetic tensors, after the previous-work TEST population had already been evaluated (M11). No TEST or VAL image, prediction, result or metadata row was read.

**Traceability.** Every number in the prose is resolved from a declared table cell (`reports/claims.json`). The independent auditor re-derives each one (`audit/PHASE3_INDEPENDENT_AUDIT.json`).

---

## Chapter 1 — Executive Summary

Phase 3A/B tested whether the frozen GPAT generator geometry is internally consistent and how it relates to the frequency structure of real TRAIN faces. The geometry under test:
- level-1 Haar decomposition;
- locked LL subband at gamma = 0;
- bounded tanh-scaled detail residual with a shared sigmoid mask;
- HF budget alpha (`scale_hf`) up to 0.15;
- clamp only at export.

The study covered 14,467 TRAIN frames from 1,810 canonical videos and 1,250 allocation groups, with 0 decode or integrity failures. It produced the following findings.

1. **The frozen algebra is exact as implemented.**
   - All 861 mathematical checks pass (861/861).
   - The production fp32 Haar reproduces the A10 D11 test with max-abs error 2.98e-07, against a tolerance of 1e-5.
   - At gamma = 0 the synthesised LL equals the target LL bit-for-bit inside the generator.
   - After a float32 re-decomposition the LL error is at most 4.77e-07 (float64 reference: 4.44e-16).
   - The LL branch receives exactly 0.0 gradient.
   - The closed-form bounds are attained exactly when the logits are saturated: L-infinity 0.2250 = 1.5 alpha and RMSE 0.1299 at alpha = 0.15.

2. **Real faces are LL-dominated, and the live/spoof frequency differences are small, dataset-specific and sign-inconsistent.**
   - The median bona fide video keeps only 0.0098 of its DC-removed energy in the three detail bands.
   - The live-vs-spoof Cliff's delta of this HF ratio is -0.006 in CASIA-FASD (95% cluster-bootstrap CI [-0.085, +0.071]), -0.262 in MSU-MFSD and -0.066 in SiW-Mv2.
   - Only 3 of 13 primary features change in the same direction in all three datasets.
   - The most consistent is the diagonal share of HF energy, HH/HF. Its dataset-balanced delta is -0.224 (CI [-0.286, -0.156]): spoof frames carry relatively less diagonal detail.

3. **Attack type and acquisition conditions change frequency statistics as much as liveness does.**
   - In CASIA-FASD, print and replay attacks move the HF ratio in opposite directions (+0.28 vs -0.58).
   - Within bona fide videos alone, camera and quality factors produce deltas up to +1.00 (MSU-MFSD android vs laptop, high-pass RMS) and -0.94 (CASIA-FASD low vs normal quality, HF energy).

4. **LL carries at least as much linearly decodable liveness information as the detail bands, and the detail-band cues are largely domain-specific.**
   - TRAIN-only group-aware probes on band statistics give pooled AUCs of 0.763 for LL alone, 0.723 for the three detail bands (45 features) and 0.672 for the detail bands reduced to LL's dimension.
   - The detail-band representation identifies the source dataset with macro AUC 0.987.
   - Trained on the other two TRAIN datasets, it ranks MSU-MFSD spoofs *below* bona fide (AUC 0.319).

5. **The hard LL constraint, not the HF budget, dominates what GPAT can represent.**
   - Over a 37-residual reference library, the exact optimum of the constrained approximation at gamma = 0 and alpha = 0.15 leaves a mean relative error of 0.627 for small residuals. That equals the library's mean LL energy share, 0.627.
   - Raising alpha to 1.0 at residual RMS 0.10 lowers the error only from 0.649 to 0.627.
   - At RMS 0.10, the HF-budget error accounts for 43.2 of the 1,232 + 43.2 total squared error units.

6. **The gamma ablation range is narrow, and smaller than the export error.**
   - gamma = 0.10 allows the 2x2 block means to move by at most 0.32 8-bit levels.
   - Clipping a typical alpha = 0.15 output to [-1, 1] moves them by up to 7.17 levels.
   - After uint8 export, the mean absolute block-mean drift at gamma = 0 is 0.30 levels, and the relative LL error is 1.17%.

7. **Haar has specific, measurable advantages for this design.** It is the only basis tested with
   - zero 2x2 block-mean drift from detail edits (drift gain 0.00 vs 0.51–1.48);
   - the smallest L-infinity gain (1.50 vs 2.30–2.86);
   - an exactly energy-preserving reflect transform;
   - the least seam-free shift variation (0.042 vs 0.072–0.088).

   Its energy-fraction probe AUC (0.636) is not better than the smooth bases (0.661–0.671). Basis choice is therefore a geometric, not a discriminative, argument.

None of these findings authorises a design change. Chapter 15 gives a per-component status. The decision matrix (`GPAT_PHASE3_DECISION_MATRIX.md`) gives recommendations in the four allowed categories.

---

## Chapter 2 — Research Motivation

**Missing predecessor documents.** The owner's brief refers to hypotheses from GPAT Research Phases 1 and 2. No Phase 1 or Phase 2 document exists in the repository (see `PHASE3_SOURCE_OF_TRUTH.md` §7). The hypotheses below are therefore re-derived from the frozen design and from the brief, and are stated so that they can be falsified.

- **H1 (frequency locality).** Presentation-attack artefacts concentrate in high spatial frequencies. Bona fide and spoof faces should therefore differ more in the detail bands than in LL. *Tested by:* P3.02, P3.04.
- **H2 (LL as identity/geometry carrier).** Freezing LL (gamma = 0) preserves coarse geometry and identity-bearing structure. The cost is that every residual component inside LL becomes unrepresentable. *Tested by:* P3.01 (exactness), P3.08 (cost).
- **H3 (budget adequacy).** A detail-coefficient budget of 0.15 in normalised units is large enough to express realistic artefacts and small enough to keep the image close to the target. *Tested by:* P3.08, P3.09.
- **H4 (gamma ablation meaning).** gamma ∈ {0.02, 0.05, 0.10} spans a meaningful range of controlled LL variation. *Tested by:* P3.09, P3.10.
- **H5 (Haar suitability).** The Haar basis at level 1 is a suitable decomposition for the constraint compared with smoother orthogonal bases and deeper levels. *Tested by:* P3.05, P3.06.
- **H6 (export safety).** The LL guarantee survives the conversion to an 8-bit image. *Tested by:* P3.10.
- **H7 (cross-domain stability).** Frequency cues learned on some TRAIN domains generalise to others rather than encoding the domain. *Tested by:* P3.04 cross-domain probes.

H1 and H7 are empirical. H2, H3, H5 and H6 have mathematical parts (Chapter 5) and empirical parts. H4 is a design-range question.

---

## Chapter 3 — Source Authorities and Experimental Protocol

**Authorities.** `PHASE3_SOURCE_OF_TRUTH.md` lists every authority read: the frozen specification, A10, the M7B/M7C*/M7D1 resolutions, the frozen configs, the 13 production GPAT modules and the manifests, each with its SHA-256 and last commit.

The production modules used read-only are byte-identical at three commits:
- `1af2c32`, the pre-TEST design boundary;
- `c08a8ce`, HEAD at the start of this work;
- `18ba00e`, the host clone used for execution.

Every import of a production module verifies its SHA-256 against `configs/expected_production_hashes.json`.

**Frozen decisions used as given (not tuned):**
- ptwt Haar, level 1, reflect, fp32 outside autocast;
- band mapping cA→LL, cH→LH, cV→HL, cD→HH;
- `delta_LL = tanh·0.05`, `delta_HF = tanh·scale_hf`, `M = sigmoid`;
- gamma ∈ {0, 0.02, 0.05, 0.10};
- curriculum `scale_hf` ∈ {0.02→0.05, 0.10, 0.15};
- high-pass x − Gauss9×9(σ = 1.5) with reflect-101 padding;
- decode u8/127.5 − 1;
- export clamp only at the boundary, with `teacher_uint8` as the legal 8-bit operator.

**Exploratory choices.** All are labelled POST_TEST_EXPLORATORY_TRAIN_ONLY and were frozen in `protocol/protocol_v1.yaml` before any real-data outcome was measured (`protocol/PROTOCOL_FREEZE.json`):
- the 13 primary features;
- the statistics;
- the probe set R0–R8;
- the residual library;
- the deterministic background and representative selection rules;
- the alternative bases db2, db4, sym4 and coif1;
- the extension grid: alpha ∈ {0.25, 0.5, 1.0}, gamma ∈ {0.5, 1.0}. These values are explicitly *not* production values.

The only analysis added after results were seen is a post-hoc shift diagnostic. It is labelled POST_HOC_DIAGNOSTIC_AFTER_RESULTS (Chapter 9).

**Scientific firewall.**
- Image access goes only through a TRAIN allowlist built with Arrow row filters (`split == TRAIN`). The allowlist was cross-checked against `m2_sample_accounting`.
- Every read checks: allowlist membership; a constructed path (never a directory listing); realpath inside the face root; file name = sample_id; directory = dataset; file SHA-256 = `face_png_sha256`; decoded shape 256×256×3 uint8.
- Every read and rejection is logged (`audit/DATA_ACCESS_LOG.jsonl`).
- Twelve synthetic negative and positive cases verify the rejections (`audit/FIREWALL_VALIDATION.json`). No real TEST file was opened to test the firewall.

**Units and statistics.**
- The video is the primary unit: the mean of its frames.
- Groups are `allocation_group_id`: a verified subject for CASIA-FASD and MSU-MFSD, an exact-content group for SiW-Mv2.
- Effect size: Cliff's delta, positive = spoof or attack larger, with a 95% cluster bootstrap over groups (B = 2000, seed 42; stability rechecked with seeds 1337 and 2026). Hedges' g is reported alongside.
- Tests: group-level Wilcoxon signed-rank when ≥ 80% of groups contain both classes, otherwise Mann–Whitney on group means.
- Benjamini–Hochberg FDR within each declared family: F-P302, F-P303-MACRO, F-P303-RAW, F-P305-BASIS, F-CONFOUND.
- Probes:
  - Group-aware stratified 5-fold CV with three seeds.
  - Logistic regression (C = 1, class-balanced) and a 32-unit MLP.
  - A dimension-matched PCA-15 variant.
  - EER thresholds fitted on the training fold only.

---

## Chapter 4 — TRAIN Population

![F01 TRAIN population](../figures/F01_TRAIN_population_distribution.png)

| Dataset | Frames | Canonical videos | Allocation groups | Grouping unit |
|---|---|---|---|---|
| CASIA-FASD | 3,360 | 420 | 35 | verified subject |
| MSU-MFSD | 1,600 | 200 | 25 | verified subject |
| SiW-Mv2 | 9,507 | 1,190 | 1,190 | exact-content group (**not** a subject) |
| All | 14,467 | 1,810 (704 bona fide, 1,106 spoof) | 1,250 | mixed |

**Coverage.** All 14,467 allowlisted frames were decoded and verified, with 0 failures.

**Attack coverage.** T02 lists 29 dataset × attack cells, every one with sufficient support:
- CASIA-FASD: six print codes and three replay codes, 35 groups each.
- MSU-MFSD: printed photo, iPad video, iPhone video.
- SiW-Mv2: 14 raw types grouped into print, replay, mask_2d, mask_3d, partial and makeup. The smallest cells are Mask_PaperMask and Silicone, with 12 groups each.

**Exclusions.** M2 excluded 13 frames of SiW-Mv2 TRAIN videos (SCRFD found no face). They are not part of the eligible population.

**Limitations.**
- SiW-Mv2 has no subject identifiers in the local metadata. Its 1,190 groups are canonical-video content groups, so the same person can appear in several groups. SiW-Mv2 CV folds are content-disjoint but not subject-disjoint.
- CASIA-FASD faces are pre-cropped 112-pixel faces upsampled to 256 (INTER_CUBIC). Their native high-frequency content is therefore attenuated relative to the other two datasets.
- Frames inside a video are strongly correlated. All inference therefore uses video means and group-level resampling.

---

## Chapter 5 — Mathematical Verification

### 5.1 Derivation

**Notation.** Let W be the orthonormal level-1 Haar analysis operator per channel. For a 2×2 block with pixels a, b, c, d:

- LL = (a+b+c+d)/2 = 2·(block mean)
- LH = (a+b−c−d)/2
- HL = (a−b+c−d)/2
- HH = (a−b−c+d)/2

The production band names correspond to ptwt cA, cH, cV, cD.

**Generator output.** Because W is orthonormal (W⁻¹ = Wᵀ, Parseval), the output is

x̂ = Wᵀ[LL_t + γ·0.05·tanh(u), LH_t + m⊙α·tanh(v₁), HL_t + m⊙α·tanh(v₂), HH_t + m⊙α·tanh(v₃)]

with m = σ(w) ∈ (0, 1) shared over RGB. Consequences:

1. **LL invariance.** At γ = 0, LL(x̂) = LL_t exactly. Every 2×2 block mean is preserved, because detail atoms have zero mean on each block.
2. **Per-pixel bound.** Each pixel of the residual r = x̂ − x_t receives ±½ of the LL change and ±½ of each of the three detail changes, so ‖r‖∞ ≤ (γ·0.05 + 3α)/2. At γ = 0 this is 1.5α, i.e. 0.225 at α = 0.15.
3. **Energy bound.** ‖r‖² = Σ coefficient changes², so RMSE ≤ ½·√((γ·0.05)² + 3α²).
4. **Block-mean drift.** At most γ·0.05/2 per block. At γ = 0.10 this is 0.0025 normalised, or 0.32 8-bit levels.
5. **Reachable set.** The closure of the reachable residual set is exactly the coefficient box |ΔLL| ≤ γ·0.05, |ΔXX| ≤ α. The best approximation of a target residual r* in that box is per-coefficient clipping, so the minimal error is
   E_min = Σ max(|LL(r*)| − γ·0.05, 0)² + Σ max(|XX(r*)| − α, 0)².

   This relaxation is a lower bound for any generator with this output parameterisation. It is attained in the limit of saturated logits.

### 5.2 Measured verification (P3.01, T03)

All 861 checks pass, on nine synthetic fixtures (seeds 42, 1337, 2026).

| Property | Measured | Requirement |
|---|---|---|
| D11 reproduction (uniform[−1, 1], [100,3,256,256], seed 42) | max-abs 2.98e-07 | < 1e-5 |
| Production reconstruction, all fixtures | max-abs ≤ 2.98e-07 | < 1e-5 |
| Parseval (coefficient vs image energy) | rel. error ≤ 1.95e-07 | fp32 round-off |
| LL invariance inside the generator (γ = 0) | exact in all cases (min indicator 1) | exact |
| LL invariance after fp32 re-decomposition | ≤ 4.77e-07 | fp32 round-off |
| LL invariance, independent float64 Haar | ≤ 4.44e-16 | ≈ 0 |
| Residual energy = coefficient energy | rel. error ≤ 2.04e-07 | round-off |
| Production x̂ vs float64 reference | ≤ 3.63e-07 | < 1e-5 |
| Saturated stress at γ = 0, α = 0.15 | L∞ 0.2250, RMSE 0.1299, block drift 1.8e-07 | ≤ 0.225, ≤ 0.1299, 0 |
| Autograd at γ = 0 | LL-logit grad 0.0; finite-difference rel. error 1.4e-03 | 0; < 1e-2 |
| High-pass padding vs OpenCV BORDER_REFLECT_101 | 1.2e-07 | round-off |

**Two things the checks rule out.** The bounds are tight: saturated logits reach them, so they are not loose upper estimates. The production band mapping matches the independent Haar in sign and order.

**Scope of the LL guarantee.** It holds in floating point before export. Chapter 13 measures what happens after clipping and quantisation.

---

## Chapter 6 — Frequency-Domain Investigation

![F03 HF energy](../figures/F03_live_spoof_HF_energy_distribution.png)

![F04 dataset-wise distributions](../figures/F04_datasetwise_frequency_distribution.png)

### 6.1 Energy distribution (MEASURED)

**Faces are dominated by LL.** For the median pooled bona fide video, the share of DC-removed Haar energy in the detail bands is 0.0098.

**Scale of natural detail coefficients.** The median video's 99th-percentile |coefficient| is 0.243 (LH), 0.266 (HL) and 0.072 (HH), with an LH RMS of 0.058. In CASIA-FASD the LH 99th percentile is lower, 0.148, consistent with its upsampled source. The frozen budget alpha = 0.15 is therefore about 60% of the extreme natural LH/HL coefficient, about twice the extreme natural HH coefficient, and more than twice the typical natural LH/HL RMS.

### 6.2 Live vs spoof (MEASURED, family F-P302, T23)

23 of 39 dataset × feature comparisons have BH q < 0.05. Effects are small to moderate and differ by dataset:

| Feature | CASIA-FASD δ | MSU-MFSD δ | SiW-Mv2 δ |
|---|---|---|---|
| HF ratio (DC removed) | -0.006 [-0.085, +0.071] | -0.262 [-0.369, -0.157] | -0.066 (q = 0.077) |
| log HF energy | -0.275 | +0.179 | +0.015 |
| HH / HF | -0.488 [-0.580, -0.393] | -0.029 | -0.154 |
| Fourier band B4 fraction | +0.171 | -0.336 | -0.092 |
| high-pass RMS | -0.256 | +0.101 | -0.008 |
| LL std (DC removed) | -0.247 | +0.519 [+0.487, +0.553] | — |

Only 3 of the 13 primary features have the same sign in all three datasets. The dataset-balanced pooled deltas are:
- HH/HF: -0.224 [-0.286, -0.156];
- HF ratio: -0.111 [-0.160, -0.063].

**Interpretation.**
- *Exploratory association:* in this TRAIN population, spoofed faces do not systematically carry *more* high-frequency energy. If anything they carry slightly less, and relatively less diagonal detail.
- *Plausible explanation:* recapture through a printer or screen low-pass filters and re-samples the face, while bona fide capture keeps sensor-level diagonal texture. This is not tested causally here.
- *Weight of evidence:* the single largest live/spoof effect among the primary features is in an LL statistic: MSU-MFSD LL standard deviation, δ = +0.519.

### 6.3 Fourier and high-pass views (MEASURED)

![F07 radial spectra](../figures/F07_radial_power_spectra.png)

![F08 directional spectra](../figures/F08_directional_power_spectra.png)

![F10 high-pass statistics](../figures/F10_highpass_statistics.png)

Radial and directional spectra (T08) show the same picture: the bona fide and spoof curves overlap at low frequency and separate mainly in the top octave, with a dataset-specific sign.

**The Haar, Fourier and high-pass summaries are close to redundant.** Spearman correlations across all frames:
- HF ratio vs the production high-pass energy fraction: ρ = 0.99;
- log HF energy vs high-pass RMS: ρ = 0.99;
- HF ratio vs Fourier B4 fraction: ρ = 0.72.

### 6.4 DC removal (MEASURED)

![F09 DC removal](../figures/F09_DC_removal_effect.png)

Computed on the original (DC-included) image, the HF ratio correlates with mean luminance at ρ = 0.47. After per-channel DC removal the correlation is ρ = 0.12.

The DC share of LL also differs between classes in MSU-MFSD: 0.169 for bona fide vs 0.053 for spoof. Uncentred HF ratios therefore partly measure brightness. All primary HF ratios in this report are DC-removed.

---

## Chapter 7 — Attack-Wise Investigation

![F05 attack-wise energy](../figures/F05_attackwise_wavelet_energy.png)

![F06 raw attack heatmap](../figures/F06_raw_attack_frequency_heatmap.png)

**Significance rates (T06, T07, T23).**
- 89 of 130 attack-macro × feature comparisons are significant after FDR.
- 202 of 338 raw-attack comparisons are significant after FDR.

**Attack-specific directions (MEASURED).**
- **CASIA-FASD.** Print raises the HF ratio (δ = +0.28); replay lowers it (δ = -0.58, CI [-0.70, -0.47]). The Fourier B4 fraction behaves the same way (+0.46 vs -0.41). Raw code 7 (replay) gives -0.71 and raw code 6 (print) gives +0.52. Pooling print and replay into "spoof" therefore cancels a large effect, which is why the pooled CASIA-FASD HF-ratio delta is near zero.
- **MSU-MFSD.**
  - Replay raises LL contrast strongly (δ = +0.96) and HF energy (+0.45).
  - Print lowers both (-0.35, -0.36).
  - The two replay devices differ in the Fourier B4 fraction: iPhone -0.70, iPad -0.09.
- **SiW-Mv2.**
  - Print lowers HF energy (-0.40).
  - Replay lowers the diagonal share (-0.51).
  - 3D masks lower the HF ratio (-0.32).
  - Paper masks raise HF energy (+0.67, only 12 groups).
  - Partial attacks diverge: Partial_Mouth +0.54, Mask_TransparentMask -0.50.

**Acquisition confounds (family F-CONFOUND, MEASURED).** 49 of 78 comparisons *within one class* are significant. Within bona fide videos only:
- MSU-MFSD android vs laptop: high-pass RMS δ = +1.00, HF ratio δ = +0.89.
- CASIA-FASD low vs normal quality: log HF energy δ = -0.94, LL std δ = -1.00.

These acquisition effects are larger than any live/spoof effect in F-P302.

**What can be concluded.**
- *Exploratory association:* frequency statistics are attack-specific and capture-specific; "spoof" is not a single frequency phenomenon.
- *Research limitation:* attack type, capture device and session are partially aliased in these datasets, so none of these effects is causal.

---

## Chapter 8 — Subband Discriminability

![F11 probe AUC](../figures/F11_subband_probe_AUC.png)

**Probe setup.** The probes are *diagnostic*. They answer "how much label information is linearly or shallowly decodable from these summaries". They are not detectors and say nothing about the downstream performance of GPAT or of any previous-work method.

- Each representation is a fixed set of per-band statistics.
- Dimensions: 15 for each single band and for RGB; 45 for HF; 60 for all Haar bands; 32 for Fourier; 15 for high-pass.
- The PCA-15 variants equalise dimension.

**Pooled results (logistic regression, mean over 5 group folds × 3 seeds, T10).**

| Representation | AUC | Note |
|---|---|---|
| R0 RGB | 0.764 | |
| R1 LL | 0.763 | seed-42 OOF group-bootstrap CI [0.739, 0.786] |
| R2 LH | 0.667 | |
| R3 HL | 0.610 | |
| R4 HH | 0.657 | |
| R5 HF, all 45 features | 0.723 | |
| R5 HF, PCA-15 | 0.672 | CI [0.651, 0.689] |
| R6 all Haar bands | 0.800 | |
| R7 Fourier | 0.698 | |
| R8 high-pass | 0.644 | |

**Nonlinear probe (MLP).** The MLP raises every representation: LL 0.846, HF 0.852, HF PCA-15 0.826, all bands 0.896. The ordering LL ≳ HF at equal dimension persists.

**Within each dataset (MEASURED).**
- MSU-MFSD: LL 0.974 vs HF 0.935.
- CASIA-FASD: LL 0.850 vs HF 0.948. This is the only dataset where HF clearly exceeds LL.
- SiW-Mv2: LL 0.709 vs HF 0.699. HL alone is 0.526, i.e. near chance.

The training-fold AUC of the pooled LL probe is 0.771, so these linear probes are not overfitting.

![F12 cross-domain](../figures/F12_subband_probe_cross_domain.png)

**Cross-domain behaviour (MEASURED, T12).**
- **Leave-one-dataset-out, logistic regression.**
  - HF gives 0.319 on MSU-MFSD (inverted), 0.515 on SiW-Mv2, and 0.383 on CASIA-FASD for HL.
  - Under the same protocol LL gives 0.979 on MSU-MFSD and 0.591 on SiW-Mv2.
  - High-pass gives 0.354 on MSU-MFSD.
- **Single-source.** SiW-Mv2 → MSU-MFSD gives HF 0.350 vs LL 0.977.
- **Nonlinear probe.** The MLP partly repairs the inversion (HF LODO → MSU-MFSD 0.761).

**Dataset identity.** A three-class dataset-identity probe separates the TRAIN datasets with macro AUC:
- HF: 0.987 (balanced accuracy 0.933);
- all Haar bands: 0.994;
- LL: 0.943;
- Fourier: 0.923.

**Interpretation.**
- *Exploratory association:* the detail-band statistics that separate bona fide from spoof *inside* a TRAIN dataset change direction *across* datasets, and they encode the dataset itself almost perfectly. In this TRAIN population HF cues behave as domain-specific shortcuts more than as a shared artefact signature.
- *Research limitation:* the probes see fixed summaries, not images. A CNN could find shared HF structure that these summaries miss. The inversion results show only that the *summary-level* HF cue is not shared.

---

## Chapter 9 — Wavelet Basis Research

![F13 basis comparison](../figures/F13_wavelet_basis_comparison.png)

**Bases compared (level 1, T13, T14).** Haar, db2, db4, sym4 and coif1, all orthogonal.

**Mathematical and geometric properties (MATHEMATICAL DERIVATION + MEASURED).**

- **L∞ gain.** The maximum pixel change per unit detail budget is the column-wise sum of |synthesis atoms|. It is 1.50 for Haar, against 2.30 (db2), 2.47 (coif1), 2.64 (sym4) and 2.86 (db4).
  - The Haar bound "L∞ ≤ 1.5 α" does **not** transfer to other bases.
  - Equal-L∞ budgets would need α = 0.079 for db4 instead of 0.15.
- **2×2 block-mean drift per unit budget with LL locked.**
  - Haar: 0.00. Only Haar's detail atoms have zero mean on every 2×2 block.
  - Other bases: 0.51 (db4), 0.96 (coif1), 1.40 (db2), 1.48 (sym4).
  - For any non-Haar basis, "LL locked" does not mean "local means preserved" in pixel space.
- **Energy under the production reflect mode.** The coefficient/image energy ratio is 1.000 for Haar. The other bases inflate it, for example db4 at 1.081 on average and up to 1.123, because reflect padding is not orthogonal for filters longer than 2.
  - Border coefficients carry 0.031 of detail energy for Haar vs 0.149 for db4.
  - For db2 the level-1 detail energy differs by 0.514 between reflect and periodization.
- **Runtime.** Haar forward is 0.258 ms/image vs 0.328 ms for db2 (CPU, 8 threads). The differences are immaterial.

![F15 shift sensitivity](../figures/F15_wavelet_shift_sensitivity.png)

**Shift sensitivity (MEASURED, plus a disclosed protocol defect).**
- **Frozen measurement and its defect.** The frozen protocol measured shift sensitivity with a circular roll (periodization). On non-periodic face crops a roll moves the wrap seam (column 255 next to column 0) relative to the wavelet grid. For a 2-tap filter the seam falls inside a coefficient's support in only one of the two phases, so the frozen measurement reports Haar as the *most* shift-sensitive basis (dxy shift: 1.27 vs 0.11 for coif1). That result is dominated by the seam.
- **Two seam-free measurements.**
  - The pre-registered production-compatible test: a 248-pixel crop shifted by one pixel, ptwt reflect.
  - A POST_HOC_DIAGNOSTIC_AFTER_RESULTS: the same roll, excluding coefficients within one filter length of any border.
- **Result of the seam-free measurements.** Both agree, and Haar is the *least* shift-sensitive at level 1:
  - crop test: 0.042 vs 0.072–0.088;
  - interior-only test: 0.042 vs 0.069–0.071.
- **Status.** The frozen T16 values are kept unchanged; panel A of F15 shows them with the caveat.

**Discriminability (EXPLORATORY ASSOCIATION).**
- A 6-feature probe on level-3 energy fractions gives pooled AUC 0.636 for Haar (seed SD 0.002) vs 0.661 (db2) and 0.671 (sym4). Within CASIA-FASD, Haar is highest (0.744 vs sym4 0.628).
- 43 of 60 basis × dataset live/spoof effects are FDR-significant (family F-P305-BASIS).
- No basis is uniformly more discriminative.

**Constrained approximation per basis (MEASURED, coefficient domain).**
- At level 1, γ = 0 and equal α = 0.15, the mean library error is 0.649 for Haar vs 0.704 (db2) and 0.713 (coif1).
- With L∞-matched budgets db4 reaches 0.756.
- Haar does not lose representational power relative to the smooth bases under this constraint.

---

## Chapter 10 — Decomposition Level Research

![F14 level comparison](../figures/F14_decomposition_level_comparison.png)

**What changes as the level deepens (T15, Haar).** The locked approximation subspace shrinks, so more of a residual becomes editable.

| Level | Mean unreachable fraction of library residuals | L∞ gain | 2×2 block-mean drift gain | Editable detail energy of a live face (median) |
|---|---|---|---|---|
| 1 | 0.627 | 1.50 | 0.00 | 0.0098 |
| 2 | 0.449 | 2.250 | 0.750 | 0.0335 |
| 3 | 0.314 | 2.625 | 1.125 | 0.0857 |

**Monotonicity (MATHEMATICAL DERIVATION, verified).** The detail subspaces are nested, so the unreachable fraction can only decrease with level. This holds for all 15 basis × level rows (`monotone_all`).

**The cost (MEASURED).**
- Beyond level 1, locking the coarse approximation no longer preserves 2×2 block means. Block-mean drift gain rises to 0.750 at level 2.
- The worst-case pixel change per unit budget grows.
- At unit-RMS residuals the box-constrained error falls only from 0.922 to 0.885, because the budget, not the subspace, becomes the binding constraint.

**Interpretation.** Level 1 is the only level at which "LL locked" coincides with "every 2×2 neighbourhood mean preserved". That is the property GPAT's identity and geometry argument relies on. Deeper levels buy representational freedom by giving that property up.

---

## Chapter 11 — Artifact Approximation

![F16 residual library](../figures/F16_reference_residual_library.png)

**Why the reference is synthetic.** No real TRAIN spoof frame is pixel-registered to a bona fide frame, so a true "spoof residual" cannot be defined without fabricating an alignment. The optional real-residual experiment is therefore NOT_APPLICABLE (T25).

**The synthetic residual library (T17).** 37 unit-RMS residual shapes, scaled to RMS 0.01, 0.03, 0.10 and 0.30:
- DC, colour cast, gradients, low-frequency blob;
- oscillations at periods 2–32 in three orientations;
- checkerboard, Gabor, DoG, beat pattern;
- white, low-pass, high-pass and 1/f noise at three seeds.

**Measured approximation error.** The exact constrained optimum was computed in the coefficient domain for 6,216 residual × magnitude × configuration cases. Measured error matches the closed-form E_min to 7.3e-12.

![F17 approximation error](../figures/F17_constrained_approximation_error.png)

**Results at γ = 0, α = 0.15 (MEASURED, T18–T20).**
- **Small residuals (RMS 0.01).** Mean relative squared error 0.627 (median 0.839). This equals the library's mean LL energy share (0.627): the loss is entirely the locked LL component.
- **Residual RMS 0.10.** Mean error 0.649. The loss splits into LL 1,232 and HF budget 43.2 (squared normalised units summed over the library).
- **Residual RMS 0.30.** Mean error 0.793. The HF budget now binds: 2,952 vs LL 11,087.

**Per family at RMS 0.10.**
- Unrepresentable or nearly so:
  - DC, colour cast, gradients and low-frequency blobs: 1.000;
  - DoG: 0.986;
  - 1/f noise: 0.841;
  - Gabor: 0.815;
  - period-4–32 oscillations: 0.674.
- Mostly representable:
  - white noise: 0.284;
  - the Nyquist checkerboard: 0.062, the only residual living entirely in HH.

**Interpretation.**
- *Mathematical derivation + measured:* at γ = 0 GPAT can represent only the part of an artefact that is orthogonal to 2×2 block means. Colour, brightness, gradient, moiré at periods ≥ 4 and blur-like (DoG) artefacts are largely outside the reachable set.
- *Plausible explanation:* this is the intended price of the LL lock.
- *Research limitation:* the library is designed, not sampled from real attacks, so the *fraction* of real-artefact energy that falls in LL is not measured here.

---

## Chapter 12 — Gamma and Residual Budget

![F18 gamma sensitivity](../figures/F18_gamma_sensitivity.png)

![F19 HF budget](../figures/F19_HF_budget_sensitivity.png)

![F20 gamma x alpha](../figures/F20_gamma_budget_error_heatmap.png)

### 12.1 HF budget (alpha) at γ = 0 (MEASURED, T20)

| Residual RMS 0.10 | α = 0.02 | α = 0.05 | α = 0.15 (frozen max) | α = 1.0 (extension) |
|---|---|---|---|---|
| mean relative error | 0.900 | 0.793 | 0.649 | 0.627 |

**Findings.**
- The early-curriculum budgets 0.02 and 0.05 are binding. For white noise the error is 0.789 at α = 0.02 vs 0.284 at 0.15.
- At the frozen maximum the budget is close to non-binding for residuals up to RMS 0.10:
  - at RMS 0.03 the HF-budget error is 0.44 units;
  - raising α to 1.0 removes only 0.649 − 0.627 of relative error.
- It binds only for strong residuals: RMS 0.30 gives 0.793 at α = 0.15 vs 0.631 at α = 1.0.
- About 2.5% of native output pixels leave [−1, 1] at RMS 0.10.
- *Answer to H3:* α = 0.15 is not the main restriction. The LL lock is.

### 12.2 Gamma at α = 0.15 (MEASURED, T19)

**Frozen range (γ ≤ 0.10).** At most 0.005 of LL change per coefficient. This matters only for very small residuals:
- RMS 0.01: 0.627 → 0.379;
- RMS 0.03: 0.629 → 0.536;
- RMS 0.10: 0.649 → 0.619.

**Exploratory extension (not a production value).**
- γ = 0.5 at RMS 0.01: 0.042.
- γ = 1.0 at RMS 0.10: 0.401.
- At γ = 0.10, a colour cast of RMS 0.10 remains at 0.953.

**Interpretation.**
- *Measured + derived:* the frozen γ ablations differ from γ = 0 by at most 0.32 8-bit levels of block mean. That is below the 0.5-level quantisation step.
- *Design-range assessment:* as a representational-capacity ablation the frozen range spans little variation. As a *controlled small perturbation* of the identity-bearing band it is coherent.
- Whether the ablations change GPAT behaviour measurably cannot be answered without training (RQ13).

---

## Chapter 13 — Numerical Precision and Export

![F21 export stages](../figures/F21_float_vs_clipping_vs_uint8.png)

![F22 drift distribution](../figures/F22_LL_drift_distribution.png)

**Setup.** 96 deterministic TRAIN bona fide backgrounds, combined with library and worst-case residuals at the frozen γ/α configurations (T22).

**Export stages (MEASURED; white noise RMS 0.10, γ = 0, α = 0.15).**

| Stage | max 2×2 block-mean drift (8-bit levels) | relative LL error |
|---|---|---|
| native float (generator output) | 1.4e-17 (normalised) | ≈ 0 |
| clipped to [−1, 1] | 7.17 | 1.13% |
| uint8 / PNG round trip (`teacher_uint8`) | 7.50 | 1.17% |
| reference block-mean projection + uint8 (exploratory) | 0.25 | 0.21% |

**Further observations.**
- **How much is clipped.** Clipping touches 3.4% of pixels for white noise and 4.8% for the saturated worst case. The worst-case relative LL error after uint8 is 2.39%.
- **Typical drift.** The mean absolute post-export block-mean drift at γ = 0 is 0.30 levels. That is comparable to the *maximum* LL movement the γ = 0.10 ablation is allowed in float (0.32 levels).
- **Separability of the ablations.** After export, the LL difference between γ = 0 and γ = 0.10 is of the same order as export noise, and clipping errors are about 20× larger in the worst blocks.

**The exploratory reference projection** clips while preserving each 2×2 block mean, with bisection on a per-block offset. It keeps the float LL exactly and limits the uint8 drift to 0.25 levels. The costs:
- larger pixel deviation from the native output: RMSE 0.0141 vs 0.0106 for plain clipping;
- a larger detail-energy change: -5.1% vs -3.6%.

It is reported as a candidate for a separate extension only.

![F23 precision](../figures/F23_numerical_precision_comparison.png)

**Precision paths (MEASURED, T21).**
- **Production fp32 on TRAIN backgrounds.**
  - Reconstruction max-abs: 3.0e-07.
  - LL re-decomposition error at γ = 0: 4.8e-07.
  - fp32 vs fp64 x̂: 3.4e-07.
- **CPU bf16 autocast boundary.** The wavelet path is bitwise equal to the no-autocast result (indicator 1).
- **CUDA fp16 autocast boundary.** Checked once while the GPU was idle. x̂ is float32, LL is exact (indicator 1), and the difference from CPU fp32 is 3.6e-07.
- **Exploratory stress only.** Running the transform itself in reduced precision would break the LL guarantee: bf16 LL error 0.0156 (about 2 levels), fp16 0.0020. This supports the frozen rule of keeping the DWT/IDWT outside autocast.

---

## Chapter 14 — Statistical Analysis

**Effect-size families (T23).**

| Family | Comparisons | q < 0.05 |
|---|---|---|
| F-P302 live vs spoof | 39 | 23 |
| F-P303-MACRO attack macro vs live | 130 | 89 |
| F-P303-RAW raw attack vs live | 338 | 202 |
| F-P305-BASIS basis × dataset | 60 | 43 |
| F-CONFOUND within-class acquisition factors | 78 | 49 |

**How the statistics are built.**
- Every delta has a 95% cluster bootstrap CI over allocation groups, stratified by group composition, B = 2000.
- Re-running the bootstrap with seeds 1337 and 2026 changed CI bounds by at most about 0.016 (`frequency/bootstrap_mc_stability.json`).
- Video means remove frame multiplicity. Group resampling handles subjects (CASIA-FASD, MSU-MFSD) and content groups (SiW-Mv2).

**Limitations of the comparisons.**
1. **Many comparisons at once.** FDR is controlled within families, not across them. Families were declared before the data were seen.
2. **Correlated features.** Several of the 13 primary features are monotone transforms of one another (Chapter 6.3), so they are not independent tests.
3. **Sample size.** CASIA-FASD and MSU-MFSD have only 35 and 25 groups, so their CIs are wide even where effects are large.
4. **Content groups are not subjects.** SiW-Mv2 inference treats content groups as independent. If one person appears in several groups, the CIs are optimistic.
5. **Interpretation.** Effect sizes are associations in a convenience population. They are not causal attributions to attack mechanisms.
6. **Probe dependence.** Probe AUCs depend on the summary representation. Differences of about 0.02 between representations are within the fold-to-fold spread (F11 bars show the fold range).

---

## Chapter 15 — GPAT Design Implications

The status values below describe *current evidence*. They authorise no change.

| Design choice | Status | Basis |
|---|---|---|
| Haar basis | **SUPPORTED_BY_CURRENT_EVIDENCE** | It is the only basis with zero block-mean drift (0.00), the lowest L∞ gain (1.50), exact energy under reflect (1.000) and the lowest seam-free shift sensitivity (0.042). Its constrained approximation is no worse (0.649). Its discriminability is not superior (0.636 vs 0.671); this matters only if the basis were chosen for discrimination, which the design does not claim. |
| Level-1 decomposition | **SUPPORTED_BY_CURRENT_EVIDENCE** | It is the only level at which the LL lock equals local-mean preservation (drift gain 0.00 vs 0.750 at level 2). Deeper levels add editable energy (0.0098 → 0.0857) by giving up that property. |
| Hard LL constraint (γ = 0) | **PARTIALLY_SUPPORTED** | It is exact as implemented (Chapter 5). However, it excludes 0.627 of the mean library residual energy, and LL carries as much linearly decodable liveness information as HF (0.763 vs 0.672 at matched dimension). The constraint is coherent for identity and geometry preservation, but it limits which artefacts GPAT can synthesise. |
| HF residual budget (α ≤ 0.15) | **SUPPORTED_BY_CURRENT_EVIDENCE** (frozen max) / **PARTIALLY_SUPPORTED** (curriculum start) | At 0.15 it is near-non-binding up to RMS 0.10 (0.649 vs 0.627 at α = 1). It is below the 99th-percentile natural LH coefficient (0.243) but above the HH one (0.072). The early-curriculum budgets 0.02–0.05 are binding (0.900, 0.793). |
| Gamma ablation range {0.02, 0.05, 0.10} | **CHALLENGED_BY_CURRENT_EVIDENCE** (as a capacity ablation) | The maximum float LL movement (0.32 levels) is below one quantisation step and comparable to the mean post-export drift (0.30 levels). Approximation changes little at RMS ≥ 0.03 (0.629 → 0.536). The values remain valid as a minimal-perturbation sanity ablation. |
| High-pass representation | **SUPPORTED_BY_CURRENT_EVIDENCE** (implementation) / **INCONCLUSIVE** (information content) | Padding and kernel match OpenCV reflect-101 (1.2e-07). High-pass statistics are almost redundant with Haar HF (0.99), and their pooled probe AUC (0.644) and LODO MSU-MFSD AUC (0.354) mirror HF. |
| Artifact-encoder input (HP RGB + upsampled LH/HL/HH, no LL; A10 D10.16) | **REQUIRES_FURTHER_INVESTIGATION** | The input deliberately excludes LL, consistent with the design. However, the same HF content identifies the TRAIN dataset at AUC 0.987 and inverts across domains (0.319). Whether the learned artifact code encodes domain rather than attack needs Phase 3C leakage probes on actual encoder features. |
| Export policy (clamp at export, `teacher_uint8`) | **CHALLENGED_BY_CURRENT_EVIDENCE** (for the LL guarantee after export) | The LL guarantee is exact in float but not after export: up to 7.17 levels of block-mean drift and 1.17% relative LL error. A block-mean-preserving projection limits this to 0.25 levels. It is an exploratory reference, not a proposal. |

---

## Chapter 16 — Scientific Limitations

1. **Post-TEST exploratory status.** The previous-work TEST population was evaluated in M11 before this study. Phase 3 never accessed TEST or VAL, and no finding here was selected using TEST results. However, the study is not pre-registered in the sense of preceding all evaluation, and its findings must not be treated as confirmatory.
2. **TRAIN-only.** Every empirical result concerns the TRAIN population. Generalisation claims ("domain shortcut") refer to TRAIN-internal domains only.
3. **Dataset confounding.**
   - Dataset, capture device, resolution history (CASIA-FASD upsampling) and attack mix are aliased.
   - Within-class acquisition effects reach +1.00.
4. **Correlated frames.** Video means and group resampling address frame correlation; residual within-group correlation across videos remains.
5. **SiW-Mv2 content groups.** They are not subject-disjoint, so CV and bootstrap independence is optimistic for SiW-Mv2.
6. **No real spoof residual ground truth.** Approximation results rest on a designed residual library (Chapter 11).
7. **Diagnostic probes.**
   - They see fixed statistics.
   - Their AUCs bound neither GPAT nor any detector.
   - Linear and shallow models only.
8. **Wavelet boundary effects.**
   - Reflect padding inflates non-Haar energy (1.081 for db4).
   - The frozen circular-shift protocol was seam-contaminated (Chapter 9). It is disclosed and complemented, not replaced.
9. **No new GPAT downstream evidence.**
   - No GPAT model was trained, no bank generated, no detector evaluated.
   - Every statement about GPAT behaviour concerns the generator *parameterisation*, not learned generators.
10. **Export operator assumption.** No GPAT bank exporter exists. The export analysis assumes the qualified `teacher_uint8` conversion.

---

## Chapter 17 — Recommendations for Phase 3C and Phase 4

These are research recommendations, not approved design decisions. Each one is tied to evidence above.

1. **Phase 3C: identity and domain leakage of HF content** (from Chapter 8: dataset-identity AUC 0.987; LODO inversion 0.319).
   - Probe the actual artifact-encoder features for dataset, device and identity information.
   - Use TRAIN-only, group-aware CV.
2. **Phase 3C: geometry sensitivity of the LL lock** (from Chapters 5 and 10).
   - Quantify how much face-geometry and identity-embedding change different γ and level choices cause on TRAIN faces.
   - Include the export path.
3. **Export LL drift (INVESTIGATE_FURTHER).**
   - If GPAT banks are ever authorised, measure the post-export LL drift on real generator outputs.
   - Evaluate a block-mean-preserving export only as a separately authorised extension (Chapter 13).
4. **Gamma ablation semantics (INVESTIGATE_FURTHER).**
   - Before any γ-ablation training, record whether the ablation is meant as a capacity test or as a sanity perturbation.
   - The frozen range supports only the latter (Chapter 12).
5. **Real-artefact LL share (INSUFFICIENT_EVIDENCE).**
   - Estimating how much real presentation-artefact energy lies in LL requires registered bona fide/spoof pairs.
   - These do not exist in the current data. A controlled capture would be needed.
6. **Shift-protocol correction.** Future wavelet shift tests should use crop-based or interior-only measures (Chapter 9).

---

## Chapter 18 — Reproducibility and Audit

**Code and run identity.**
- Code: `research/gpat_phase3/`, an isolated research package. Production modules are imported read-only with hash verification.
- Protocol: `protocol/protocol_v1.yaml`, SHA-256 in `protocol/PROTOCOL_FREEZE.json`.
- Commands: `audit/REPRODUCIBILITY_COMMANDS.md`.
- Environment: `audit/ENVIRONMENT_LOCK.json`. It records the venv package freeze, CUDA device and research code hashes, and which code files changed after the protocol freeze. Those were presentation and audit code only (figures, tables layout, report and audit scripts); computed stages were not re-run with changed analysis code.

**Measured stage wall times** (`audit/STAGE_TIMINGS.csv`, full TRAIN run, 16 workers):

| Stage | Wall time (s) |
|---|---|
| math | 3.7 |
| features (all frames) | 311 |
| freq | 15 |
| attack | 15 |
| probes | 294 |
| wavelets | 27 |
| approx | 1237 |
| numerical | 485 |
| total of completed stages | 2,396 |

**Execution history.**
- A smoke run (6 bona fide + 6 spoof videos per dataset) preceded the full run.
- Two smoke launch failures were fixed before any measurement and are preserved in `launch/`:
  - a YAML quoting error;
  - a wrong assumption that `split_v1.sha256` is the face hash. It is the frame hash.

**Evidence and audit outputs.**
- `audit/EVIDENCE_SHA256.txt`: hashes every run file.
- `audit/PHASE3_INDEPENDENT_AUDIT.json` / `.md`: an independent auditor that imports none of the research package checks the 15 required properties. Its result is reported there, not asserted here.
- `reports/claims.json`: every number in this report, with its source selector.

**Disclosures.**
- *During host discovery, before the firewall code existed:*
  - a short directory listing showed two file names in each `faces_256/<dataset>` directory; no image was opened;
  - `git fetch --dry-run` was run on the host clone.
- Python packages were installed unpinned into an isolated venv; the exact versions are recorded.
- File access times could not be used as evidence of non-access to TEST, because checking them would have required touching TEST rows.
