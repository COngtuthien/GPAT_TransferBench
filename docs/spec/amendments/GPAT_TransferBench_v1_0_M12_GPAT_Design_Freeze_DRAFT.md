# GPAT-TransferBench v1.0 — M12 GPAT research-design freeze (DRAFT)

| Field | Value |
|---|---|
| Status | **DRAFT_PENDING_OWNER_APPROVAL**. Authorizes nothing: no GPAT code change, training, bank, downstream run, TEST access or DINOv3. |
| Machine-readable companion | `configs/amendments/gpat_m12_design_freeze.DRAFT.yaml` (generated and checked by `tools/m12_gpat_design_freeze_draft.py`) |
| Pre-exposure boundary | commit `1af2c32` (2026-12-02T05:43:47Z), before the first TEST inference at 05:45:57Z |
| Bound files | 61 GPAT design files, all unchanged since the boundary |
| Amends | nothing. The frozen spec (sha `f7d23716…`) and Amendments A1–A10 remain in force; this draft records which parts were fixed before TEST exposure. |

Each item below carries a provenance label:
- **[PRE]**: fixed in a file tracked at the pre-exposure boundary. It may be presented as preregistered.
- **[NEW]**: suggested in M12, after the previous-work TEST results were seen. It must **never** be presented as preregistered. Subtypes:
  - **[NEW-VAL]**: derived only from pre-exposure TRAIN/VAL evidence.
  - **[NEW-PROTOCOL]**: motivated by the fact of exposure, not by any TEST value.
  - **[NEW-TEST-INFORMED, QUARANTINED]**: influenced by TEST values. Excluded from GPAT design.

## 1. Scientific motivation [PRE]

Spec §0, §1 and §29.1–2 set out the problem. Existing spoof-transfer approaches can alter facial content, copy frequency blocks directly, or generate the whole image with no architectural guarantee that the live target is preserved.

GPAT learns source-conditioned spoof evidence as a **bounded wavelet residual**. With γ = 0, the target's low-frequency (LL) band is hard-locked. The aim is synthetic spoofs whose content stays attributable to the live target while their attack evidence is attributable to the real spoof source.

## 2. Research hypotheses [PRE, spec §1, verbatim in substance]

- **H1 Target preservation.** GPAT has higher target identity similarity and lower geometric/topological drift than unconstrained full-image conversion methods.
- **H2 Artifact transfer.** GPAT does not win by producing an almost unchanged live face. Source-to-synthetic artifact similarity and attack-family consistency stay non-collapsed.
- **H3 Downstream utility.** Replacing a fixed portion of real-spoof training examples with an equal-budget GPAT bank improves or maintains real held-out FAS performance relative to other generators.
- **H4 Supervision effect.** Attack-type labels improve artifact controllability, and identity supervision mainly reduces source-identity leakage. Tested separately with B0/B1/B2/B3.
- **H5 Hard wavelet constraint.** γ = 0 with wavelet-residual output gives a better geometry–artifact Pareto trade-off than full RGB, RGB residual, or γ > 0.
- **H6 Confounds excluded.** Improvements are not explained by more synthetic data, a stronger evaluator, a different threshold, a generator fingerprint, or leakage.
- **Claim rule (spec §1.1).** The "geometry-preserving, source-conditioned, bounded wavelet-residual spoof transfer framework" claim is allowed only if H1, H2 and H5 are supported. "First …" claims are prohibited.

## 3. Planned method components [PRE]

- **E_art (spec §9.2).** ResNet-18 IMAGENET1K_V1 with a 12-channel conv1. The spatial code is layer3 and the global code is L2-normalised GAP(layer4). Type head (B1/B3) and GRL identity adversary (B2/B3).
- **G_res (spec §9.3).** NAFResidualUNet with FiLM conditioning. Output is a 12-channel tanh-bounded delta plus a sigmoid mask. s_hf = 0.15 and γ = 0. Haar level-1 DWT with reflect padding.
- **Provenance map A (spec §9.4).** Stored for every sample. It is not used by the common detector.
- **Losses and weights (spec §10.1–10.3)** as resolved by A10 (D01–D14), M7B, M7C2a/b and M7C4 (bound files):
  - L_id, L_lm, L_parse, L_low (re-DWT);
  - L_artcon, L_spec;
  - L_budget, L_TV, L_bg;
  - non-saturating PatchGAN;
  - L_type, L_idadv.
- **Schedule (spec §10.5).** As amended by **M7D1-A1** (only the lambda_adv one-epoch ramp at u5526–u6630) and run under the ATOMIC_AMP_BACKOFF_RETRY policy.
- **Generator selection (spec §10.6 / A10 D14).** VAL-only percentile-rank SelectionScore over EMA epochs 10–60.
- **Existing pre-exposure state:**
  - GPAT-B0 seed 42 is complete, with VAL-selected EMA epoch 28 (sha `01fd718a…`).
  - Seed 1337 was owner-stopped after a confirmed stage-1 generator collapse whose root cause has **not** been inferred.
  - Seed 2026 and B1–B3 have not started.

## 4. Expected mechanisms [PRE, spec §9–§11, §29]

- **Geometry preservation.** The hard LL lock (γ = 0) and the bounded HF residual limit what the generator can change in low-frequency structure. The geometry losses (id, landmarks, parsing, LL) penalise drift.
- **Artifact transfer.** E_art encodes source spoof evidence. L_artcon and L_spec pull the synthetic image's high-pass feature and spectral profile toward the source. The mask M localises the change.
- **No-op collapse protection.** L_budget's minimum artifact hinge and L_artcon's margin term protect against producing an unchanged target (H2). The seed-1337 collapse shows this protection can fail. Investigating that failure is pre-registered (§7).

## 5. Fair baseline comparisons [PRE: spec §17–§18, A1, A9]

- **Primary comparison.** GPAT-B0 (E08) against the track-A identity-free binary baselines: E01, E02, E03, E04 (controlled adaptation), E05 and E06c.
  - Same ResNet-18 evaluator, same bank budget, same synthetic share, same VAL-frozen threshold rule.
  - Paired subject-level bootstrap for ΔACER and ΔAUC on identical TEST videos.
  - Holm–Bonferroni over the GPAT-B0-vs-binary-baseline family; effect sizes reported.
- **E00 real-only** is the lower-bound reference.
- **B3 vs native baselines.** GPAT-B3 vs E06b belongs to the native track B, and is reported separately.
- **Fixed comparison rows.** The baseline detectors and their TEST predictions are frozen and **must not be retrained or re-inferred**. GPAT is compared against these fixed records.
- **DiffFAS** is excluded (A9) and is not a comparator.

## 6. Ablation requirements [PRE: spec §17.1–§17.2, §5.3]

- **Supervision ablation.** B0/B1/B2/B3 (λ_type 0/0.2, λ_idadv 0/0.1), giving E08–E11.
- **Output-space ablation.**
  - A0: full RGB.
  - A1: RGB residual. (This ablation ID is unrelated to Amendment A1.)
  - A2–A4: γ = 0.10, 0.05, 0.02.
  - A5: γ = 0, the main configuration.
- **Provenance / quality extension.** G0–G3 and the shuffle control. These are a separate extension detector, never the main generator comparison.
- **Interpretation.** Spec Appendix C governs. For example: if γ > 0 clearly beats γ = 0 on downstream or ArtSim, report the Pareto front and change the claim rather than forcing γ = 0.

## 7. TRAIN/VAL-only development criteria [PRE, except where marked]

- **[PRE]** Generator health is judged on TRAIN diagnostics and VAL pairs only:
  - no exact target copies on the fixed 32-pair TRAIN diagnostic set (M7D1-N2 rule);
  - mask and artifact not collapsed;
  - spec §10.6 VAL metrics (ID cosine, NME, Dice, LFErr, ArtSim).
- **[PRE]** Seed-1337 remediation follows backlog sections E–H:
  1. RC1 deterministic replay u1→u2210, which must reach parity with the original trajectory;
  2. attribution at u2167;
  3. test hypotheses 1–7;
  4. adopt a fix class only if TRAIN evidence supports it causally.

  **No blind hyperparameter tuning.**
- **[PRE]** Spec §27 rules: a failed seed is re-run as the same seed after a technical fix and never replaced. OOM handling is implementation-only and keeps the effective batch.
- **[NEW-PROTOCOL]** If a remediation changes the training method, it applies to **all** seeds. GPAT-B0 seed 42 must then be re-run under the remediated method (as was done for M7D1-A1), unless the fix is shown to be bitwise inert on the seed-42 trajectory. Both outcomes go into the post-exposure change register.
- **[NEW-VAL]** VAL is close to saturated for the downstream detectors: 6/24 M10 runs had VAL ACER = 0, visible in the pre-exposure M10 closure `aba6909`. GPAT downstream reporting should therefore pre-register the VAL tie counts and the selected-threshold interval alongside the frozen spec rule. The rule itself stays unchanged.

## 8. Resource requirements (estimates from pre-exposure evidence)

| Item | Basis | Estimate |
|---|---|---|
| One GPAT 60-epoch run | B0 seed 42: 2026-10-10T15:27:13Z → 2026-10-16T05:15:09Z on one RTX 3090 | ≈ 5.6 GPU-days |
| Finish E08 (seeds 1337, 2026) | 2 runs, plus the RC1 replay (≈ 2 epochs) | ≈ 11–12 GPU-days, +5.6 if seed 42 must be re-run |
| E09–E11 (B1/B2/B3 × 3 seeds) | 9 runs, plus a 10-epoch E_art warmup for B1/B3 (not measured) | ≈ 50 GPU-days + warmup |
| A0–A4 (× 3 seeds) | 15 runs | ≈ 84 GPU-days |
| GPAT banks | N_syn = TRAIN spoof frames = 8838 images per bank | generation time not measured |
| ResNet-18 downstream | M10 mean ≈ 17.8 min per detector | ≈ 0.3 h per detector |
| DINOv3 secondary | not measured; not authorized | — |

The GPU host is shared: other users' processes were running during M11. The full spec matrix is on the order of 150 single-GPU days. Sequencing and scope are owner decisions, and any reduction of the matrix is a scope amendment that must be **recorded before any GPAT TEST access**.

## 9. Reproducibility and independent audit requirements [PRE, plus process]

- **Per-run evidence (spec §0.1/§22):** code commit, config hash, manifest hash, checkpoint hash, seed, environment lock and per-sample predictions.
- **Determinism.** Deterministic CUDA where it is qualified. Batch-order prediction and replay parity are qualified as in M6/M7.
- **Per-milestone audit.** An independent audit tool that does not import the training code, with gates and evidence SHA256 lists.
- **Firewall evidence [NEW-PROTOCOL].** Every GPAT milestone audit records that no firewall-forbidden path was opened, and appends any design change to the post-exposure change register.

## 10. Evaluation firewall and leakage controls

The firewall is defined in `outputs/audit/M12_ANALYSIS/M12_TEST_CONTAMINATION_RISK_ASSESSMENT.md` §4 (F1–F8), with a machine-readable copy in `development_firewall`. In summary:
- the M11/M12 TEST results are forbidden inputs to any GPAT decision;
- one pre-registered GPAT TEST pass, with no interim looks;
- the spec §18 analysis plan is fixed in advance;
- an untouched confirmatory population is decided before bank generation.

## 11. Ideas raised after exposure

| ID | Idea | Label | Permitted use |
|---|---|---|---|
| N1 | Untouched confirmatory evaluation population | NEW-PROTOCOL | Owner decision before any GPAT bank |
| N2 | Post-exposure change register and path allowlist | NEW-PROTOCOL | Process control |
| N3 | Re-run seed 42 if a remediation changes the method | NEW-PROTOCOL | Development rule |
| N4 | Pre-registered reporting of VAL saturation (tie counts, threshold interval) | NEW-VAL | Reporting only; spec rule unchanged |
| N5 | Report threshold-free metrics (AUC/EER) with equal prominence to ACER, plus discordant-pair equivalents | NEW-TEST-INFORMED (motivated by the ACER/AUC reversal seen on TEST) | Reporting only, pre-registered before the GPAT pass. **Never a design or selection criterion.** |
| N6 | Dataset-stratified reporting, given SiW-Mv2's dominance | NEW (Q-14 composition is pre-exposure; emphasis is TEST-informed) | Reporting only |
| Q1 | Emphasising makeup/replay/print artifacts, MSU-specific behaviour, or frequency-transfer elements because some baselines scored lower error on them | **QUARANTINED: TEST-INFORMED** | **Forbidden** for GPAT design, augmentation, weighting or selection |
| Q2 | Adopting DSDG-like or FreqSub-like components because E06c/E02 scored low ACER | **QUARANTINED: TEST-INFORMED** | **Forbidden** |
| Q3 | Changing seeds, evaluator emphasis or metric emphasis according to the previous-work seed or rank pattern | **QUARANTINED: TEST-INFORMED** | **Forbidden** |

## 12. Owner decisions required before this draft can become active

1. Approve the pre-exposure boundary (`1af2c32`) and the 61 bound files as the GPAT design freeze.
2. Approve firewall F1–F8.
3. Decide the seed-1337 path: RC1 replay authorization, and the acceptance criteria for any fix.
4. Decide on an untouched confirmatory population (N1), before any GPAT bank.
5. Decide scope and sequencing of the spec matrix (§8) given the resources, recorded before any GPAT TEST access.
6. Decide whether DINOv3 (spec §14.2) will be run for previous work and for GPAT. It is mandatory in the spec and not yet authorized.
