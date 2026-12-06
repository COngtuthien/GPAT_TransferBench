# GPAT Phase 3A + 3B: Executive Summary

**Status:** POST_TEST_EXPLORATORY_TRAIN_ONLY. TRAIN data only, no TEST or VAL access, no GPAT training, and no change to any frozen decision.

**Document version v1.1 (documentation correction).** v1.0 is preserved unchanged; see `CORRECTION_NOTICE_v1.1.md`. No number changed. The corrections:
- Frozen H1 is *target preservation* (identity and geometry), not an HF-locality assumption. Phase 3A/B tests none of the frozen hypotheses H1–H6.
- P3.07 and P3.11 are DEFERRED_TO_PHASE3C.
- P3.08-REAL remains unsupported, because no registered real live/spoof residual ground truth exists.
- The [[lib_ll_mean]] unreachable share applies to the designed synthetic library only.
- Summary-feature leakage is not learned-encoder leakage.

**Scope.**
- [[n_frames]] TRAIN frames: [[n_videos]] videos, [[n_groups]] allocation groups, from CASIA-FASD, MSU-MFSD and SiW-Mv2.
- [[n_math_checks]] synthetic mathematical checks.
- A [[lib_n]]-shape residual library, tested on [[x_n_bg]] TRAIN bona fide backgrounds.

## What was established

1. **The frozen GPAT algebra is exact.** [[n_math_pass]]/[[n_math_checks]] checks pass.
   - D11 error is [[m02_d11]].
   - At gamma = 0, LL is preserved exactly in float, and the LL branch gradient is [[m11_llgrad_g0]].
   - The bounds are attained exactly: L-infinity [[m09_linf_g0]] = 1.5 alpha and RMSE [[m09_rmse_g0]].
2. **Faces are LL-dominated.** The median detail-energy share is [[live_hf_ratio_c]].
3. **Live/spoof frequency differences are small, dataset-specific and attack-specific.**
   - Only [[n_sign_consistent]]/[[n_pooled_features]] features are sign-consistent across the three datasets.
   - In CASIA-FASD, print and replay move the HF ratio in opposite directions ([[a_casia_print_hfc]] / [[a_casia_replay_hfc]]).
4. **In band summary statistics, LL carries as much linear liveness information as HF, and HF summary cues look like domain shortcuts.**
   - Probe AUC: LL [[p_ll]] vs HF [[p_hf_pca]] at matched dimension.
   - HF summary statistics identify the dataset with AUC [[id_hf]].
   - An HF probe trained on two datasets inverts on MSU-MFSD (AUC [[x_lodo_msu_hf]]).
   - These are hand-crafted summary-feature probes. They are not evidence of leakage in GPAT's learned artifact encoder, which was not trained or probed.
5. **On a designed synthetic residual library, the LL lock, not alpha, limits what the GPAT parameterisation can represent.**
   - The mean residual of the designed synthetic library loses [[lib_ll_mean]] of its energy at gamma = 0. This is not an estimate for real attack artefacts.
   - alpha = 0.15 is near-non-binding up to RMS 0.10 ([[e_g0_a15_m10]] vs [[e_a100_m10]] at alpha = 1).
6. **The gamma ablations move block means by at most [[x_native_g10_lsb]] 8-bit levels,** below one quantisation step.
7. **The LL guarantee does not survive export.** Clipping and uint8 export give up to [[x_clip_lsb]] levels of block-mean drift and [[x_u8_rel]] relative LL error.
8. **Haar at level 1 is the unique tested choice for which "LL locked" means "every 2x2 mean preserved".**
   - Drift gain: Haar [[bm_haar]], other bases [[bm_db4]]–[[bm_sym4]], Haar level 2 [[lv_bm_2]].
   - Haar has the smallest L-infinity gain ([[g_haar]]) and the least seam-free shift sensitivity ([[sh_crop_haar]]).
   - It has no discriminative advantage ([[bp_haar]] vs [[bp_sym4]]).

## Design status (evidence only, no change authorised)

| Component | Status |
|---|---|
| Haar basis, level 1 | SUPPORTED_BY_CURRENT_EVIDENCE |
| Hard LL constraint | PARTIALLY_SUPPORTED |
| alpha <= 0.15 | SUPPORTED (max) / PARTIALLY_SUPPORTED (curriculum start) |
| gamma ablation range | CHALLENGED_BY_CURRENT_EVIDENCE (as a capacity ablation) |
| High-pass representation | SUPPORTED (implementation) / INCONCLUSIVE (information content) |
| Artifact-encoder input | REQUIRES_FURTHER_INVESTIGATION |
| Export policy | CHALLENGED_BY_CURRENT_EVIDENCE (for the post-export LL guarantee) |

**Next research step.** Phase 3C (P3.07 and P3.11, DEFERRED_TO_PHASE3C), owner authorisation required:
- domain and identity leakage probes on artifact-encoder features;
- geometry sensitivity of the LL lock, including the export path.
