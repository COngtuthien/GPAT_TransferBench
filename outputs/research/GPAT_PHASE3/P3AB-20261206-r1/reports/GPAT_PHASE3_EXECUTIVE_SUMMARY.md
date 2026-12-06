# GPAT Phase 3A + 3B: Executive Summary

**Status:** POST_TEST_EXPLORATORY_TRAIN_ONLY. TRAIN data only, no TEST or VAL access, no GPAT training, and no change to any frozen decision.

**Scope.**
- 14,467 TRAIN frames: 1,810 videos, 1,250 allocation groups, from CASIA-FASD, MSU-MFSD and SiW-Mv2.
- 861 synthetic mathematical checks.
- A 37-shape residual library, tested on 96 TRAIN bona fide backgrounds.

## What was established

1. **The frozen GPAT algebra is exact.** 861/861 checks pass.
   - D11 error is 2.98e-07.
   - At gamma = 0, LL is preserved exactly in float, and the LL branch gradient is 0.0.
   - The bounds are attained exactly: L-infinity 0.2250 = 1.5 alpha and RMSE 0.1299.
2. **Faces are LL-dominated.** The median detail-energy share is 0.0098.
3. **Live/spoof frequency differences are small, dataset-specific and attack-specific.**
   - Only 3/13 features are sign-consistent across the three datasets.
   - In CASIA-FASD, print and replay move the HF ratio in opposite directions (+0.28 / -0.58).
4. **LL carries as much linear liveness information as HF, and HF cues look like domain shortcuts.**
   - Probe AUC: LL 0.763 vs HF 0.672 at matched dimension.
   - HF identifies the dataset with AUC 0.987.
   - An HF probe trained on two datasets inverts on MSU-MFSD (AUC 0.319).
5. **The LL lock, not alpha, limits what GPAT can represent.**
   - The mean library residual loses 0.627 of its energy at gamma = 0.
   - alpha = 0.15 is near-non-binding up to RMS 0.10 (0.649 vs 0.627 at alpha = 1).
6. **The gamma ablations move block means by at most 0.32 8-bit levels,** below one quantisation step.
7. **The LL guarantee does not survive export.** Clipping and uint8 export give up to 7.17 levels of block-mean drift and 1.17% relative LL error.
8. **Haar at level 1 is the unique tested choice for which "LL locked" means "every 2x2 mean preserved".**
   - Drift gain: Haar 0.00, other bases 0.51–1.48, Haar level 2 0.750.
   - Haar has the smallest L-infinity gain (1.50) and the least seam-free shift sensitivity (0.042).
   - It has no discriminative advantage (0.636 vs 0.671).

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

**Next research step.** Phase 3C, owner authorisation required:
- domain and identity leakage probes on artifact-encoder features;
- geometry sensitivity of the LL lock, including the export path.
