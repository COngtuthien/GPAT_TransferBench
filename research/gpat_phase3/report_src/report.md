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

The study covered [[n_frames]] TRAIN frames from [[n_videos]] canonical videos and [[n_groups]] allocation groups, with [[n_decode_fail]] decode or integrity failures. It produced the following findings.

1. **The frozen algebra is exact as implemented.**
   - All [[n_math_checks]] mathematical checks pass ([[n_math_pass]]/[[n_math_checks]]).
   - The production fp32 Haar reproduces the A10 D11 test with max-abs error [[m02_d11]], against a tolerance of 1e-5.
   - At gamma = 0 the synthesised LL equals the target LL bit-for-bit inside the generator.
   - After a float32 re-decomposition the LL error is at most [[m05_redwt_max]] (float64 reference: [[m05_ref64_max]]).
   - The LL branch receives exactly [[m11_llgrad_g0]] gradient.
   - The closed-form bounds are attained exactly when the logits are saturated: L-infinity [[m09_linf_g0]] = 1.5 alpha and RMSE [[m09_rmse_g0]] at alpha = 0.15.

2. **Real faces are LL-dominated, and the live/spoof frequency differences are small, dataset-specific and sign-inconsistent.**
   - The median bona fide video keeps only [[live_hf_ratio_c]] of its DC-removed energy in the three detail bands.
   - The live-vs-spoof Cliff's delta of this HF ratio is [[d_casia_hfc]] in CASIA-FASD (95% cluster-bootstrap CI [[[d_casia_hfc_lo]], [[d_casia_hfc_hi]]]), [[d_msu_hfc]] in MSU-MFSD and [[d_siw_hfc]] in SiW-Mv2.
   - Only [[n_sign_consistent]] of [[n_pooled_features]] primary features change in the same direction in all three datasets.
   - The most consistent is the diagonal share of HF energy, HH/HF. Its dataset-balanced delta is [[pool_hhhf]] (CI [[[pool_hhhf_lo]], [[pool_hhhf_hi]]]): spoof frames carry relatively less diagonal detail.

3. **Attack type and acquisition conditions change frequency statistics as much as liveness does.**
   - In CASIA-FASD, print and replay attacks move the HF ratio in opposite directions ([[a_casia_print_hfc]] vs [[a_casia_replay_hfc]]).
   - Within bona fide videos alone, camera and quality factors produce deltas up to [[cf_msu_cam_hprms_live]] (MSU-MFSD android vs laptop, high-pass RMS) and [[cf_casia_low_logehf_live]] (CASIA-FASD low vs normal quality, HF energy).

4. **LL carries at least as much linearly decodable liveness information as the detail bands, and the detail-band cues are largely domain-specific.**
   - TRAIN-only group-aware probes on band statistics give pooled AUCs of [[p_ll]] for LL alone, [[p_hf]] for the three detail bands (45 features) and [[p_hf_pca]] for the detail bands reduced to LL's dimension.
   - The detail-band representation identifies the source dataset with macro AUC [[id_hf]].
   - Trained on the other two TRAIN datasets, it ranks MSU-MFSD spoofs *below* bona fide (AUC [[x_lodo_msu_hf]]).

5. **The hard LL constraint, not the HF budget, dominates what GPAT can represent.**
   - Over a [[lib_n]]-residual reference library, the exact optimum of the constrained approximation at gamma = 0 and alpha = 0.15 leaves a mean relative error of [[e_g0_a15_m01]] for small residuals. That equals the library's mean LL energy share, [[lib_ll_mean]].
   - Raising alpha to 1.0 at residual RMS 0.10 lowers the error only from [[e_g0_a15_m10]] to [[e_a100_m10]].
   - At RMS 0.10, the HF-budget error accounts for [[hferr_a15_m10]] of the [[llerr_a15_m10]] + [[hferr_a15_m10]] total squared error units.

6. **The gamma ablation range is narrow, and smaller than the export error.**
   - gamma = 0.10 allows the 2x2 block means to move by at most [[x_native_g10_lsb]] 8-bit levels.
   - Clipping a typical alpha = 0.15 output to [-1, 1] moves them by up to [[x_clip_lsb]] levels.
   - After uint8 export, the mean absolute block-mean drift at gamma = 0 is [[x_u8_mean_lsb]] levels, and the relative LL error is [[x_u8_rel]].

7. **Haar has specific, measurable advantages for this design.** It is the only basis tested with
   - zero 2x2 block-mean drift from detail edits (drift gain [[bm_haar]] vs [[bm_db4]]–[[bm_sym4]]);
   - the smallest L-infinity gain ([[g_haar]] vs [[g_db2]]–[[g_db4]]);
   - an exactly energy-preserving reflect transform;
   - the least seam-free shift variation ([[sh_crop_haar]] vs [[sh_crop_coif1]]–[[sh_crop_sym4]]).

   Its energy-fraction probe AUC ([[bp_haar]]) is not better than the smooth bases ([[bp_db2]]–[[bp_sym4]]). Basis choice is therefore a geometric, not a discriminative, argument.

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
| CASIA-FASD | [[casia_frames]] | [[casia_videos]] | [[casia_groups]] | verified subject |
| MSU-MFSD | [[msu_frames]] | [[msu_videos]] | [[msu_groups]] | verified subject |
| SiW-Mv2 | [[siw_frames]] | [[siw_videos]] | [[siw_groups]] | exact-content group (**not** a subject) |
| All | [[n_frames]] | [[n_videos]] ([[n_live_videos]] bona fide, [[n_spoof_videos]] spoof) | [[n_groups]] | mixed |

**Coverage.** All [[n_frames_analysed]] allowlisted frames were decoded and verified, with [[n_decode_fail]] failures.

**Attack coverage.** T02 lists [[n_raw_attack_cells]] dataset × attack cells, every one with sufficient support:
- CASIA-FASD: six print codes and three replay codes, 35 groups each.
- MSU-MFSD: printed photo, iPad video, iPhone video.
- SiW-Mv2: 14 raw types grouped into print, replay, mask_2d, mask_3d, partial and makeup. The smallest cells are Mask_PaperMask and Silicone, with 12 groups each.

**Exclusions.** M2 excluded [[siw_m2_excluded]] frames of SiW-Mv2 TRAIN videos (SCRFD found no face). They are not part of the eligible population.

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

All [[n_math_checks]] checks pass, on nine synthetic fixtures (seeds 42, 1337, 2026).

| Property | Measured | Requirement |
|---|---|---|
| D11 reproduction (uniform[−1, 1], [100,3,256,256], seed 42) | max-abs [[m02_d11]] | < 1e-5 |
| Production reconstruction, all fixtures | max-abs ≤ [[m03_max]] | < 1e-5 |
| Parseval (coefficient vs image energy) | rel. error ≤ [[m04_max]] | fp32 round-off |
| LL invariance inside the generator (γ = 0) | exact in all cases (min indicator [[m05_internal_min]]) | exact |
| LL invariance after fp32 re-decomposition | ≤ [[m05_redwt_max]] | fp32 round-off |
| LL invariance, independent float64 Haar | ≤ [[m05_ref64_max]] | ≈ 0 |
| Residual energy = coefficient energy | rel. error ≤ [[m07_max]] | round-off |
| Production x̂ vs float64 reference | ≤ [[m10_max]] | < 1e-5 |
| Saturated stress at γ = 0, α = 0.15 | L∞ [[m09_linf_g0]], RMSE [[m09_rmse_g0]], block drift [[m09_bm_g0]] | ≤ 0.225, ≤ 0.1299, 0 |
| Autograd at γ = 0 | LL-logit grad [[m11_llgrad_g0]]; finite-difference rel. error [[m11_fd_max]] | 0; < 1e-2 |
| High-pass padding vs OpenCV BORDER_REFLECT_101 | [[m12_hp]] | round-off |

**Two things the checks rule out.** The bounds are tight: saturated logits reach them, so they are not loose upper estimates. The production band mapping matches the independent Haar in sign and order.

**Scope of the LL guarantee.** It holds in floating point before export. Chapter 13 measures what happens after clipping and quantisation.

---

## Chapter 6 — Frequency-Domain Investigation

![F03 HF energy](../figures/F03_live_spoof_HF_energy_distribution.png)

![F04 dataset-wise distributions](../figures/F04_datasetwise_frequency_distribution.png)

### 6.1 Energy distribution (MEASURED)

**Faces are dominated by LL.** For the median pooled bona fide video, the share of DC-removed Haar energy in the detail bands is [[live_hf_ratio_c]].

**Scale of natural detail coefficients.** The median video's 99th-percentile |coefficient| is [[live_LH_q99]] (LH), [[live_HL_q99]] (HL) and [[live_HH_q99]] (HH), with an LH RMS of [[live_LH_rms]]. In CASIA-FASD the LH 99th percentile is lower, [[casia_live_LH_q99]], consistent with its upsampled source. The frozen budget alpha = 0.15 is therefore about 60% of the extreme natural LH/HL coefficient, about twice the extreme natural HH coefficient, and more than twice the typical natural LH/HL RMS.

### 6.2 Live vs spoof (MEASURED, family F-P302, T23)

[[n_p302_sig]] of [[n_p302]] dataset × feature comparisons have BH q < 0.05. Effects are small to moderate and differ by dataset:

| Feature | CASIA-FASD δ | MSU-MFSD δ | SiW-Mv2 δ |
|---|---|---|---|
| HF ratio (DC removed) | [[d_casia_hfc]] [[[d_casia_hfc_lo]], [[d_casia_hfc_hi]]] | [[d_msu_hfc]] [[[d_msu_hfc_lo]], [[d_msu_hfc_hi]]] | [[d_siw_hfc]] (q = [[d_siw_hfc_q]]) |
| log HF energy | [[d_casia_logehf]] | [[d_msu_logehf]] | [[d_siw_logehf]] |
| HH / HF | [[d_casia_hhhf]] [[[d_casia_hhhf_lo]], [[d_casia_hhhf_hi]]] | [[d_msu_hhhf]] | [[d_siw_hhhf]] |
| Fourier band B4 fraction | [[d_casia_b4]] | [[d_msu_b4]] | [[d_siw_b4]] |
| high-pass RMS | [[d_casia_hprms]] | [[d_msu_hprms]] | [[d_siw_hprms]] |
| LL std (DC removed) | [[d_casia_llstd]] | [[d_msu_llstd]] [[[d_msu_llstd_lo]], [[d_msu_llstd_hi]]] | — |

Only [[n_sign_consistent]] of the [[n_pooled_features]] primary features have the same sign in all three datasets. The dataset-balanced pooled deltas are:
- HH/HF: [[pool_hhhf]] [[[pool_hhhf_lo]], [[pool_hhhf_hi]]];
- HF ratio: [[pool_hfc]] [[[pool_hfc_lo]], [[pool_hfc_hi]]].

**Interpretation.**
- *Exploratory association:* in this TRAIN population, spoofed faces do not systematically carry *more* high-frequency energy. If anything they carry slightly less, and relatively less diagonal detail.
- *Plausible explanation:* recapture through a printer or screen low-pass filters and re-samples the face, while bona fide capture keeps sensor-level diagonal texture. This is not tested causally here.
- *Weight of evidence:* the single largest live/spoof effect among the primary features is in an LL statistic: MSU-MFSD LL standard deviation, δ = [[d_msu_llstd]].

### 6.3 Fourier and high-pass views (MEASURED)

![F07 radial spectra](../figures/F07_radial_power_spectra.png)

![F08 directional spectra](../figures/F08_directional_power_spectra.png)

![F10 high-pass statistics](../figures/F10_highpass_statistics.png)

Radial and directional spectra (T08) show the same picture: the bona fide and spoof curves overlap at low frequency and separate mainly in the top octave, with a dataset-specific sign.

**The Haar, Fourier and high-pass summaries are close to redundant.** Spearman correlations across all frames:
- HF ratio vs the production high-pass energy fraction: ρ = [[rho_hfc_hpfrac]];
- log HF energy vs high-pass RMS: ρ = [[rho_logehf_hprms]];
- HF ratio vs Fourier B4 fraction: ρ = [[rho_hfc_b4]].

### 6.4 DC removal (MEASURED)

![F09 DC removal](../figures/F09_DC_removal_effect.png)

Computed on the original (DC-included) image, the HF ratio correlates with mean luminance at ρ = [[rho_luma_hforig]]. After per-channel DC removal the correlation is ρ = [[rho_luma_hfc]].

The DC share of LL also differs between classes in MSU-MFSD: [[msu_live_dcshare]] for bona fide vs [[msu_spoof_dcshare]] for spoof. Uncentred HF ratios therefore partly measure brightness. All primary HF ratios in this report are DC-removed.

---

## Chapter 7 — Attack-Wise Investigation

![F05 attack-wise energy](../figures/F05_attackwise_wavelet_energy.png)

![F06 raw attack heatmap](../figures/F06_raw_attack_frequency_heatmap.png)

**Significance rates (T06, T07, T23).**
- [[n_macro_sig]] of [[n_macro]] attack-macro × feature comparisons are significant after FDR.
- [[n_raw_sig]] of [[n_raw]] raw-attack comparisons are significant after FDR.

**Attack-specific directions (MEASURED).**
- **CASIA-FASD.** Print raises the HF ratio (δ = [[a_casia_print_hfc]]); replay lowers it (δ = [[a_casia_replay_hfc]], CI [[[a_casia_replay_hfc_lo]], [[a_casia_replay_hfc_hi]]]). The Fourier B4 fraction behaves the same way ([[a_casia_print_b4]] vs [[a_casia_replay_b4]]). Raw code 7 (replay) gives [[r_casia7_hfc]] and raw code 6 (print) gives [[r_casia6_hfc]]. Pooling print and replay into "spoof" therefore cancels a large effect, which is why the pooled CASIA-FASD HF-ratio delta is near zero.
- **MSU-MFSD.**
  - Replay raises LL contrast strongly (δ = [[a_msu_replay_llstd]]) and HF energy ([[a_msu_replay_logehf]]).
  - Print lowers both ([[a_msu_print_llstd]], [[a_msu_print_logehf]]).
  - The two replay devices differ in the Fourier B4 fraction: iPhone [[r_msu_iphone_b4]], iPad [[r_msu_ipad_b4]].
- **SiW-Mv2.**
  - Print lowers HF energy ([[a_siw_print_logehf]]).
  - Replay lowers the diagonal share ([[a_siw_replay_hhhf]]).
  - 3D masks lower the HF ratio ([[a_siw_mask3d_hfc]]).
  - Paper masks raise HF energy ([[a_siw_mask2d_logehf]], only [[a_siw_mask2d_n]] groups).
  - Partial attacks diverge: Partial_Mouth [[r_siw_mouth_hfc]], Mask_TransparentMask [[r_siw_transp_hfc]].

**Acquisition confounds (family F-CONFOUND, MEASURED).** [[n_confound_sig]] of [[n_confound]] comparisons *within one class* are significant. Within bona fide videos only:
- MSU-MFSD android vs laptop: high-pass RMS δ = [[cf_msu_cam_hprms_live]], HF ratio δ = [[cf_msu_cam_hfc_live]].
- CASIA-FASD low vs normal quality: log HF energy δ = [[cf_casia_low_logehf_live]], LL std δ = [[cf_casia_low_llstd_live]].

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
| R0 RGB | [[p_rgb]] | |
| R1 LL | [[p_ll]] | seed-42 OOF group-bootstrap CI [[[p_ll_lo]], [[p_ll_hi]]] |
| R2 LH | [[p_lh]] | |
| R3 HL | [[p_hl]] | |
| R4 HH | [[p_hh]] | |
| R5 HF, all 45 features | [[p_hf]] | |
| R5 HF, PCA-15 | [[p_hf_pca]] | CI [[[p_hf_pca_lo]], [[p_hf_pca_hi]]] |
| R6 all Haar bands | [[p_all]] | |
| R7 Fourier | [[p_fft]] | |
| R8 high-pass | [[p_hp]] | |

**Nonlinear probe (MLP).** The MLP raises every representation: LL [[pm_ll]], HF [[pm_hf]], HF PCA-15 [[pm_hf_pca]], all bands [[pm_all]]. The ordering LL ≳ HF at equal dimension persists.

**Within each dataset (MEASURED).**
- MSU-MFSD: LL [[pw_msu_ll]] vs HF [[pw_msu_hf]].
- CASIA-FASD: LL [[pw_casia_ll]] vs HF [[pw_casia_hf]]. This is the only dataset where HF clearly exceeds LL.
- SiW-Mv2: LL [[pw_siw_ll]] vs HF [[pw_siw_hf]]. HL alone is [[pw_siw_hl]], i.e. near chance.

The training-fold AUC of the pooled LL probe is [[p_ll_train]], so these linear probes are not overfitting.

![F12 cross-domain](../figures/F12_subband_probe_cross_domain.png)

**Cross-domain behaviour (MEASURED, T12).**
- **Leave-one-dataset-out, logistic regression.**
  - HF gives [[x_lodo_msu_hf]] on MSU-MFSD (inverted), [[x_lodo_siw_hf]] on SiW-Mv2, and [[x_lodo_casia_hl]] on CASIA-FASD for HL.
  - Under the same protocol LL gives [[x_lodo_msu_ll]] on MSU-MFSD and [[x_lodo_siw_ll]] on SiW-Mv2.
  - High-pass gives [[x_lodo_msu_hp]] on MSU-MFSD.
- **Single-source.** SiW-Mv2 → MSU-MFSD gives HF [[x_s_siw_msu_hf]] vs LL [[x_s_siw_msu_ll]].
- **Nonlinear probe.** The MLP partly repairs the inversion (HF LODO → MSU-MFSD [[x_lodo_msu_mlp_hf]]).

**Dataset identity.** A three-class dataset-identity probe separates the TRAIN datasets with macro AUC:
- HF: [[id_hf]] (balanced accuracy [[id_hf_bacc]]);
- all Haar bands: [[id_all]];
- LL: [[id_ll]];
- Fourier: [[id_fft]].

**Interpretation.**
- *Exploratory association:* the detail-band statistics that separate bona fide from spoof *inside* a TRAIN dataset change direction *across* datasets, and they encode the dataset itself almost perfectly. In this TRAIN population HF cues behave as domain-specific shortcuts more than as a shared artefact signature.
- *Research limitation:* the probes see fixed summaries, not images. A CNN could find shared HF structure that these summaries miss. The inversion results show only that the *summary-level* HF cue is not shared.

---

## Chapter 9 — Wavelet Basis Research

![F13 basis comparison](../figures/F13_wavelet_basis_comparison.png)

**Bases compared (level 1, T13, T14).** Haar, db2, db4, sym4 and coif1, all orthogonal.

**Mathematical and geometric properties (MATHEMATICAL DERIVATION + MEASURED).**

- **L∞ gain.** The maximum pixel change per unit detail budget is the column-wise sum of |synthesis atoms|. It is [[g_haar]] for Haar, against [[g_db2]] (db2), [[g_coif1]] (coif1), [[g_sym4]] (sym4) and [[g_db4]] (db4).
  - The Haar bound "L∞ ≤ 1.5 α" does **not** transfer to other bases.
  - Equal-L∞ budgets would need α = [[am_db4]] for db4 instead of 0.15.
- **2×2 block-mean drift per unit budget with LL locked.**
  - Haar: [[bm_haar]]. Only Haar's detail atoms have zero mean on every 2×2 block.
  - Other bases: [[bm_db4]] (db4), [[bm_coif1]] (coif1), [[bm_db2]] (db2), [[bm_sym4]] (sym4).
  - For any non-Haar basis, "LL locked" does not mean "local means preserved" in pixel space.
- **Energy under the production reflect mode.** The coefficient/image energy ratio is [[er_haar]] for Haar. The other bases inflate it, for example db4 at [[er_db4]] on average and up to [[er_db4_max]], because reflect padding is not orthogonal for filters longer than 2.
  - Border coefficients carry [[bd_haar]] of detail energy for Haar vs [[bd_db4]] for db4.
  - For db2 the level-1 detail energy differs by [[bd_db2_mode]] between reflect and periodization.
- **Runtime.** Haar forward is [[rt_haar]] ms/image vs [[rt_db2]] ms for db2 (CPU, 8 threads). The differences are immaterial.

![F15 shift sensitivity](../figures/F15_wavelet_shift_sensitivity.png)

**Shift sensitivity (MEASURED, plus a disclosed protocol defect).**
- **Frozen measurement and its defect.** The frozen protocol measured shift sensitivity with a circular roll (periodization). On non-periodic face crops a roll moves the wrap seam (column 255 next to column 0) relative to the wavelet grid. For a 2-tap filter the seam falls inside a coefficient's support in only one of the two phases, so the frozen measurement reports Haar as the *most* shift-sensitive basis (dxy shift: [[sh_circ_haar]] vs [[sh_circ_coif1]] for coif1). That result is dominated by the seam.
- **Two seam-free measurements.**
  - The pre-registered production-compatible test: a 248-pixel crop shifted by one pixel, ptwt reflect.
  - A POST_HOC_DIAGNOSTIC_AFTER_RESULTS: the same roll, excluding coefficients within one filter length of any border.
- **Result of the seam-free measurements.** Both agree, and Haar is the *least* shift-sensitive at level 1:
  - crop test: [[sh_crop_haar]] vs [[sh_crop_coif1]]–[[sh_crop_sym4]];
  - interior-only test: [[sh_int_haar]] vs [[sh_int_db2]]–[[sh_int_sym4]].
- **Status.** The frozen T16 values are kept unchanged; panel A of F15 shows them with the caveat.

**Discriminability (EXPLORATORY ASSOCIATION).**
- A 6-feature probe on level-3 energy fractions gives pooled AUC [[bp_haar]] for Haar (seed SD [[bp_haar_sd]]) vs [[bp_db2]] (db2) and [[bp_sym4]] (sym4). Within CASIA-FASD, Haar is highest ([[bp_haar_casia]] vs sym4 [[bp_sym4_casia]]).
- [[n_basis_sig]] of [[n_basis]] basis × dataset live/spoof effects are FDR-significant (family F-P305-BASIS).
- No basis is uniformly more discriminative.

**Constrained approximation per basis (MEASURED, coefficient domain).**
- At level 1, γ = 0 and equal α = 0.15, the mean library error is [[lib_haar_eq]] for Haar vs [[lib_db2_eq]] (db2) and [[lib_coif1_eq]] (coif1).
- With L∞-matched budgets db4 reaches [[lib_db4_lm]].
- Haar does not lose representational power relative to the smooth bases under this constraint.

---

## Chapter 10 — Decomposition Level Research

![F14 level comparison](../figures/F14_decomposition_level_comparison.png)

**What changes as the level deepens (T15, Haar).** The locked approximation subspace shrinks, so more of a residual becomes editable.

| Level | Mean unreachable fraction of library residuals | L∞ gain | 2×2 block-mean drift gain | Editable detail energy of a live face (median) |
|---|---|---|---|---|
| 1 | [[lv_unreach_1]] | [[g_haar]] | [[bm_haar]] | [[lv_ed_1]] |
| 2 | [[lv_unreach_2]] | [[lv_g_2]] | [[lv_bm_2]] | [[lv_ed_2]] |
| 3 | [[lv_unreach_3]] | [[lv_g_3]] | [[lv_bm_3]] | [[lv_ed_3]] |

**Monotonicity (MATHEMATICAL DERIVATION, verified).** The detail subspaces are nested, so the unreachable fraction can only decrease with level. This holds for all [[lv_mono]] basis × level rows (`monotone_all`).

**The cost (MEASURED).**
- Beyond level 1, locking the coarse approximation no longer preserves 2×2 block means. Block-mean drift gain rises to [[lv_bm_2]] at level 2.
- The worst-case pixel change per unit budget grows.
- At unit-RMS residuals the box-constrained error falls only from [[lv_box_1]] to [[lv_box_3]], because the budget, not the subspace, becomes the binding constraint.

**Interpretation.** Level 1 is the only level at which "LL locked" coincides with "every 2×2 neighbourhood mean preserved". That is the property GPAT's identity and geometry argument relies on. Deeper levels buy representational freedom by giving that property up.

---

## Chapter 11 — Artifact Approximation

![F16 residual library](../figures/F16_reference_residual_library.png)

**Why the reference is synthetic.** No real TRAIN spoof frame is pixel-registered to a bona fide frame, so a true "spoof residual" cannot be defined without fabricating an alignment. The optional real-residual experiment is therefore NOT_APPLICABLE (T25).

**The synthetic residual library (T17).** [[lib_n]] unit-RMS residual shapes, scaled to RMS 0.01, 0.03, 0.10 and 0.30:
- DC, colour cast, gradients, low-frequency blob;
- oscillations at periods 2–32 in three orientations;
- checkerboard, Gabor, DoG, beat pattern;
- white, low-pass, high-pass and 1/f noise at three seeds.

**Measured approximation error.** The exact constrained optimum was computed in the coefficient domain for [[n_coef_rows]] residual × magnitude × configuration cases. Measured error matches the closed-form E_min to [[f_max_formula]].

![F17 approximation error](../figures/F17_constrained_approximation_error.png)

**Results at γ = 0, α = 0.15 (MEASURED, T18–T20).**
- **Small residuals (RMS 0.01).** Mean relative squared error [[e_g0_a15_m01]] (median [[e_g0_a15_m01_med]]). This equals the library's mean LL energy share ([[lib_ll_mean]]): the loss is entirely the locked LL component.
- **Residual RMS 0.10.** Mean error [[e_g0_a15_m10]]. The loss splits into LL [[llerr_a15_m10]] and HF budget [[hferr_a15_m10]] (squared normalised units summed over the library).
- **Residual RMS 0.30.** Mean error [[e_g0_a15_m30]]. The HF budget now binds: [[hferr_a15_m30]] vs LL [[llerr_a15_m30]].

**Per family at RMS 0.10.**
- Unrepresentable or nearly so:
  - DC, colour cast, gradients and low-frequency blobs: 1.000;
  - DoG: [[e_dog_a15_m10]];
  - 1/f noise: [[e_pink_a15_m10]];
  - Gabor: [[e_gabor_a15_m10]];
  - period-4–32 oscillations: [[e_osc_a15_m10]].
- Mostly representable:
  - white noise: [[e_wn_a15_m10]];
  - the Nyquist checkerboard: [[e_cb_a15_m10]], the only residual living entirely in HH.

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
| mean relative error | [[e_a02_m10]] | [[e_a05_m10]] | [[e_g0_a15_m10]] | [[e_a100_m10]] |

**Findings.**
- The early-curriculum budgets 0.02 and 0.05 are binding. For white noise the error is [[e_wn_a02_m10]] at α = 0.02 vs [[e_wn_a15_m10]] at 0.15.
- At the frozen maximum the budget is close to non-binding for residuals up to RMS 0.10:
  - at RMS 0.03 the HF-budget error is [[hferr_a15_m03]] units;
  - raising α to 1.0 removes only [[e_g0_a15_m10]] − [[e_a100_m10]] of relative error.
- It binds only for strong residuals: RMS 0.30 gives [[e_a15_m30]] at α = 0.15 vs [[e_a100_m30]] at α = 1.0.
- About [[oor_native_a15_m10]] of native output pixels leave [−1, 1] at RMS 0.10.
- *Answer to H3:* α = 0.15 is not the main restriction. The LL lock is.

### 12.2 Gamma at α = 0.15 (MEASURED, T19)

**Frozen range (γ ≤ 0.10).** At most 0.005 of LL change per coefficient. This matters only for very small residuals:
- RMS 0.01: [[e_g0_a15_m01]] → [[e_g10_m01]];
- RMS 0.03: [[e_g0_m03]] → [[e_g10_m03]];
- RMS 0.10: [[e_g0_a15_m10]] → [[e_g10_m10]].

**Exploratory extension (not a production value).**
- γ = 0.5 at RMS 0.01: [[e_g50_m01]].
- γ = 1.0 at RMS 0.10: [[e_g100_m10]].
- At γ = 0.10, a colour cast of RMS 0.10 remains at [[e_cc_g10_m10]].

**Interpretation.**
- *Measured + derived:* the frozen γ ablations differ from γ = 0 by at most [[x_native_g10_lsb]] 8-bit levels of block mean. That is below the 0.5-level quantisation step.
- *Design-range assessment:* as a representational-capacity ablation the frozen range spans little variation. As a *controlled small perturbation* of the identity-bearing band it is coherent.
- Whether the ablations change GPAT behaviour measurably cannot be answered without training (RQ13).

---

## Chapter 13 — Numerical Precision and Export

![F21 export stages](../figures/F21_float_vs_clipping_vs_uint8.png)

![F22 drift distribution](../figures/F22_LL_drift_distribution.png)

**Setup.** [[x_n_bg]] deterministic TRAIN bona fide backgrounds, combined with library and worst-case residuals at the frozen γ/α configurations (T22).

**Export stages (MEASURED; white noise RMS 0.10, γ = 0, α = 0.15).**

| Stage | max 2×2 block-mean drift (8-bit levels) | relative LL error |
|---|---|---|
| native float (generator output) | [[x_native_g0]] (normalised) | ≈ 0 |
| clipped to [−1, 1] | [[x_clip_lsb]] | [[x_clip_rel]] |
| uint8 / PNG round trip (`teacher_uint8`) | [[x_u8_lsb]] | [[x_u8_rel]] |
| reference block-mean projection + uint8 (exploratory) | [[x_proj_u8_lsb]] | [[x_proj_u8_rel]] |

**Further observations.**
- **How much is clipped.** Clipping touches [[x_wn_clipfrac]] of pixels for white noise and [[x_wc_clipfrac]] for the saturated worst case. The worst-case relative LL error after uint8 is [[x_wc_u8_rel]].
- **Typical drift.** The mean absolute post-export block-mean drift at γ = 0 is [[x_u8_mean_lsb]] levels. That is comparable to the *maximum* LL movement the γ = 0.10 ablation is allowed in float ([[x_native_g10_lsb]] levels).
- **Separability of the ablations.** After export, the LL difference between γ = 0 and γ = 0.10 is of the same order as export noise, and clipping errors are about 20× larger in the worst blocks.

**The exploratory reference projection** clips while preserving each 2×2 block mean, with bisection on a per-block offset. It keeps the float LL exactly and limits the uint8 drift to [[x_proj_u8_lsb]] levels. The costs:
- larger pixel deviation from the native output: RMSE [[x_proj_rmse]] vs [[x_clip_rmse]] for plain clipping;
- a larger detail-energy change: [[x_proj_det]] vs [[x_clip_det]].

It is reported as a candidate for a separate extension only.

![F23 precision](../figures/F23_numerical_precision_comparison.png)

**Precision paths (MEASURED, T21).**
- **Production fp32 on TRAIN backgrounds.**
  - Reconstruction max-abs: [[n_fp32_recon]].
  - LL re-decomposition error at γ = 0: [[n_fp32_ll]].
  - fp32 vs fp64 x̂: [[n_fp32_vs64]].
- **CPU bf16 autocast boundary.** The wavelet path is bitwise equal to the no-autocast result (indicator [[n_cpu_bf16_bitwise]]).
- **CUDA fp16 autocast boundary.** Checked once while the GPU was idle. x̂ is float32, LL is exact (indicator [[n_cuda_ll_exact]]), and the difference from CPU fp32 is [[n_cuda_diff]].
- **Exploratory stress only.** Running the transform itself in reduced precision would break the LL guarantee: bf16 LL error [[n_bf16_ll]] (about 2 levels), fp16 [[n_fp16_ll]]. This supports the frozen rule of keeping the DWT/IDWT outside autocast.

---

## Chapter 14 — Statistical Analysis

**Effect-size families (T23).**

| Family | Comparisons | q < 0.05 |
|---|---|---|
| F-P302 live vs spoof | [[n_p302]] | [[n_p302_sig]] |
| F-P303-MACRO attack macro vs live | [[n_macro]] | [[n_macro_sig]] |
| F-P303-RAW raw attack vs live | [[n_raw]] | [[n_raw_sig]] |
| F-P305-BASIS basis × dataset | [[n_basis]] | [[n_basis_sig]] |
| F-CONFOUND within-class acquisition factors | [[n_confound]] | [[n_confound_sig]] |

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
| Haar basis | **SUPPORTED_BY_CURRENT_EVIDENCE** | It is the only basis with zero block-mean drift ([[bm_haar]]), the lowest L∞ gain ([[g_haar]]), exact energy under reflect ([[er_haar]]) and the lowest seam-free shift sensitivity ([[sh_crop_haar]]). Its constrained approximation is no worse ([[lib_haar_eq]]). Its discriminability is not superior ([[bp_haar]] vs [[bp_sym4]]); this matters only if the basis were chosen for discrimination, which the design does not claim. |
| Level-1 decomposition | **SUPPORTED_BY_CURRENT_EVIDENCE** | It is the only level at which the LL lock equals local-mean preservation (drift gain [[bm_haar]] vs [[lv_bm_2]] at level 2). Deeper levels add editable energy ([[lv_ed_1]] → [[lv_ed_3]]) by giving up that property. |
| Hard LL constraint (γ = 0) | **PARTIALLY_SUPPORTED** | It is exact as implemented (Chapter 5). However, it excludes [[lib_ll_mean]] of the mean library residual energy, and LL carries as much linearly decodable liveness information as HF ([[p_ll]] vs [[p_hf_pca]] at matched dimension). The constraint is coherent for identity and geometry preservation, but it limits which artefacts GPAT can synthesise. |
| HF residual budget (α ≤ 0.15) | **SUPPORTED_BY_CURRENT_EVIDENCE** (frozen max) / **PARTIALLY_SUPPORTED** (curriculum start) | At 0.15 it is near-non-binding up to RMS 0.10 ([[e_g0_a15_m10]] vs [[e_a100_m10]] at α = 1). It is below the 99th-percentile natural LH coefficient ([[live_LH_q99]]) but above the HH one ([[live_HH_q99]]). The early-curriculum budgets 0.02–0.05 are binding ([[e_a02_m10]], [[e_a05_m10]]). |
| Gamma ablation range {0.02, 0.05, 0.10} | **CHALLENGED_BY_CURRENT_EVIDENCE** (as a capacity ablation) | The maximum float LL movement ([[x_native_g10_lsb]] levels) is below one quantisation step and comparable to the mean post-export drift ([[x_u8_mean_lsb]] levels). Approximation changes little at RMS ≥ 0.03 ([[e_g0_m03]] → [[e_g10_m03]]). The values remain valid as a minimal-perturbation sanity ablation. |
| High-pass representation | **SUPPORTED_BY_CURRENT_EVIDENCE** (implementation) / **INCONCLUSIVE** (information content) | Padding and kernel match OpenCV reflect-101 ([[m12_hp]]). High-pass statistics are almost redundant with Haar HF ([[rho_hfc_hpfrac]]), and their pooled probe AUC ([[p_hp]]) and LODO MSU-MFSD AUC ([[x_lodo_msu_hp]]) mirror HF. |
| Artifact-encoder input (HP RGB + upsampled LH/HL/HH, no LL; A10 D10.16) | **REQUIRES_FURTHER_INVESTIGATION** | The input deliberately excludes LL, consistent with the design. However, the same HF content identifies the TRAIN dataset at AUC [[id_hf]] and inverts across domains ([[x_lodo_msu_hf]]). Whether the learned artifact code encodes domain rather than attack needs Phase 3C leakage probes on actual encoder features. |
| Export policy (clamp at export, `teacher_uint8`) | **CHALLENGED_BY_CURRENT_EVIDENCE** (for the LL guarantee after export) | The LL guarantee is exact in float but not after export: up to [[x_clip_lsb]] levels of block-mean drift and [[x_u8_rel]] relative LL error. A block-mean-preserving projection limits this to [[x_proj_u8_lsb]] levels. It is an exploratory reference, not a proposal. |

---

## Chapter 16 — Scientific Limitations

1. **Post-TEST exploratory status.** The previous-work TEST population was evaluated in M11 before this study. Phase 3 never accessed TEST or VAL, and no finding here was selected using TEST results. However, the study is not pre-registered in the sense of preceding all evaluation, and its findings must not be treated as confirmatory.
2. **TRAIN-only.** Every empirical result concerns the TRAIN population. Generalisation claims ("domain shortcut") refer to TRAIN-internal domains only.
3. **Dataset confounding.**
   - Dataset, capture device, resolution history (CASIA-FASD upsampling) and attack mix are aliased.
   - Within-class acquisition effects reach [[cf_msu_cam_hprms_live]].
4. **Correlated frames.** Video means and group resampling address frame correlation; residual within-group correlation across videos remains.
5. **SiW-Mv2 content groups.** They are not subject-disjoint, so CV and bootstrap independence is optimistic for SiW-Mv2.
6. **No real spoof residual ground truth.** Approximation results rest on a designed residual library (Chapter 11).
7. **Diagnostic probes.**
   - They see fixed statistics.
   - Their AUCs bound neither GPAT nor any detector.
   - Linear and shallow models only.
8. **Wavelet boundary effects.**
   - Reflect padding inflates non-Haar energy ([[er_db4]] for db4).
   - The frozen circular-shift protocol was seam-contaminated (Chapter 9). It is disclosed and complemented, not replaced.
9. **No new GPAT downstream evidence.**
   - No GPAT model was trained, no bank generated, no detector evaluated.
   - Every statement about GPAT behaviour concerns the generator *parameterisation*, not learned generators.
10. **Export operator assumption.** No GPAT bank exporter exists. The export analysis assumes the qualified `teacher_uint8` conversion.

---

## Chapter 17 — Recommendations for Phase 3C and Phase 4

These are research recommendations, not approved design decisions. Each one is tied to evidence above.

1. **Phase 3C: identity and domain leakage of HF content** (from Chapter 8: dataset-identity AUC [[id_hf]]; LODO inversion [[x_lodo_msu_hf]]).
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
| math | [[t_math]] |
| features (all frames) | [[t_features]] |
| freq | [[t_freq]] |
| attack | [[t_attack]] |
| probes | [[t_probes]] |
| wavelets | [[t_wavelets]] |
| approx | [[t_approx]] |
| numerical | [[t_numerical]] |
| total of completed stages | [[t_total]] |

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
