# GPAT-TransferBench v1.0 — M12 TEST-contamination risk assessment and GPAT development firewall

Status: **assessment, plus a firewall proposal that is DRAFT_PENDING_OWNER_APPROVAL**. The binding form of the firewall is in `configs/amendments/gpat_m12_design_freeze.DRAFT.yaml` (field `development_firewall`).

## 1. What happened, and when

| Event | Evidence | Time (UTC) |
|---|---|---|
| GPAT architecture, losses, schedule, selection rule and experiment matrix frozen | spec §9–§10, §17 (DOCX sha `f7d23716…`) | 2026-08 |
| GPAT A10/M7B/M7C contract resolutions | commits d59b9a3 … 058e976 | 2026-09-29 … 2026-10-04 |
| M7D1-A1 curriculum amendment (lambda_adv ramp only) | 4466e12 | 2026-10-10 |
| GPAT-B0 seed 42 completed; VAL-selected EMA epoch 28 | ffffa9b, 13a0252 | 2026-10-16/17 |
| GPAT-B0 seed 1337 stage-1 collapse; owner stop; root cause **not inferred** | 0321714 | 2026-10-17/18 |
| GPAT paused; deferred-fix backlog written (RC1 replay, hypotheses, candidate fix classes) | `M7D1_GPAT_DEFERRED_FIX_BACKLOG.*` | 2026-10-18 |
| M11 TEST authority activated (**pre-exposure boundary**) | 1af2c32 | 2026-12-02 05:43:47 |
| First TEST inference; first TEST result visible after both audits | M11 closure, ledger | 2026-12-02 05:45:57 onward |
| M11 closure; results reported to the owner | 01b2b98 | 2026-12-02 |

No GPAT design file changed between the pre-exposure boundary and HEAD. `tools/m12_gpat_design_freeze_draft.py --check` binds 61 files and finds all of them unchanged.

**Consequence.** Everything GPAT-specific that exists today was decided before any TEST result existed:
- hypotheses H1–H6;
- architecture, losses and weights;
- curriculum, including M7D1-A1;
- the VAL selection rule and the statistics plan;
- the seed-1337 investigation plan.

What has **not** yet been decided is exactly what remains open:
- the cause of, and fix for, the seed-1337 collapse;
- whether and how to run seed 2026 and B1–B3;
- γ / output-space ablations, bank generation, downstream runs and the final evaluation protocol.

Every one of those decisions will now be made by people who have seen the previous-work TEST results.

## 2. Is the TEST split itself contaminated?

**No data leakage has occurred:**
- No TEST image, label or prediction was used to train, select or threshold any model. That covers all 24 detectors and the GPAT-B0 seed 42 generator, whose checkpoint was VAL-selected on 2026-10-17, before exposure.
- The previous-work detectors are frozen, and TEST is spent for them: it is never to be re-inferred.

**What exists is analyst exposure.** The owner and the analyst now know:
- the previous-work TEST metrics;
- which baselines scored lower or higher error;
- the dataset and attack subgroups where errors occurred;
- the size of the margins (a few videos).

This is the "adaptive data analysis" / "garden of forking paths" risk. TEST stays statistically clean only for decisions that do not depend on what was seen. Therefore **the existing TEST split must not be treated as pristine for GPAT design**. It can still serve as a GPAT evaluation population, but only under a frozen design with disclosed exposure (§5).

## 3. Specific risks created by having seen the previous-work TEST results

| ID | Risk | Mechanism | Severity |
|---|---|---|---|
| R-C1 | **Fix selection for the seed-1337 collapse** | Several candidate fixes exist (backlog H). Picking among them, or tuning one, while knowing the downstream target (track-A ACER 0.0092–0.0238; E00 0.0185) can bias the choice toward variants expected to "win". | High |
| R-C2 | **Subgroup steering** | Knowing that errors cluster in MSU spoof videos, SiW-Mv2 makeup/replay, or print can steer GPAT's artifact emphasis, augmentation strength, attack weighting (B1/B3 λ_type) or pair sampling toward the TEST population. | High |
| R-C3 | **Variant / headline selection** | Choosing post hoc which GPAT variant (B0–B3, γ, A0–A5, G0–G3) to headline, or which evaluator or view to emphasise, after seeing which baseline is strongest. | High |
| R-C4 | **Stopping and seed handling** | Deciding to keep training, re-run, or abandon seeds depending on how GPAT "looks", instead of the spec §27 rule: re-run the same seed after a technical fix, never replace it. | Medium |
| R-C5 | **Comparison-set drift** | Dropping or re-labelling baselines (e.g. emphasising E00 or E04 as comparators) after seeing results. A9 predates exposure and is not affected. | Medium |
| R-C6 | **Protocol drift** | Changing metric emphasis (ACER vs AUC), threshold rules, the bootstrap unit or the multiplicity family after seeing which favours GPAT. | Medium |
| R-C7 | **Repeated GPAT TEST looks** | Evaluating several GPAT variants on TEST sequentially and adapting between looks. Each look reuses the same 379 videos. | High if allowed |
| R-C8 | **Narrative contamination** | Framing GPAT hypotheses around what worked for baselines (e.g. "frequency transfer works, so…") and presenting that as preregistered. | Medium |

Mitigations already in place:
- M12 analysed only the aggregate tables and the audited counts.
- No per-video TEST score was read.
- No list of hard TEST videos was produced.
- No subject-, video- or frame-level TEST detail was extracted.

## 4. GPAT development firewall (proposed)

**F1. Forbidden inputs.** These may not be used for any GPAT design, training, fix-selection, hyperparameter, augmentation, loss, checkpoint-selection or variant-selection decision:
- `outputs/audit/M11_TEST/**`, `outputs/audit/M11_TEST_BACKUP/**` and `outputs/audit/M12_ANALYSIS/**`;
- the TEST output root on the HDD and its laptop backup;
- every TEST row, frame or prediction.

These inputs remain permitted for describing and reporting the completed previous-work experiments, and as fixed comparison rows in a pre-registered GPAT evaluation.

**F2. Permitted inputs:**
- TRAIN, within the track's information budget;
- VAL, for the pre-registered selection rules only;
- M7 TRAIN-only diagnostics;
- M10 TRAIN/VAL records;
- the pre-exposure backlog.

**F3. Pre-exposure baseline.** The 61 design files bound at commit `1af2c32` are the pre-exposure baseline.

**F4. Post-exposure change register.** Any later change to a bound file, or any new GPAT decision, goes into the `post_exposure_change_register` before it is used. Each entry records:
1. what changed and why;
2. the TRAIN/VAL evidence it relies on;
3. an explicit statement that no TEST-derived information was used;
4. the commit.

In the paper, such changes are labelled post-exposure.

**F5. Seed-1337 remediation follows the pre-exposure plan.**
- The diagnosis is the RC1 deterministic replay plus attribution (backlog sections E–G).
- A fix class from backlog section H may be adopted only once it is causally supported by TRAIN diagnostics.
- Acceptance criteria are TRAIN/VAL only: non-collapse, generator metrics on VAL pairs, and the spec §10.6 selection rule.
- No downstream TEST or VAL-detector performance may be used to choose between fixes.

**F6. One pre-registered GPAT TEST pass.**
- The full list of GPAT runs to be evaluated on TEST is frozen in an authority (variants × seeds × evaluator × view) **before** any GPAT TEST access.
- Every listed run is evaluated exactly once and reported, whatever the outcome.
- There are no interim TEST looks.

**F7. Fixed analysis plan.** The spec §18 plan is the analysis plan. It covers the paired subject-level bootstrap (GPAT-B0 vs each binary-track baseline, on identical TEST predictions) with Holm–Bonferroni, and the primary metrics ACER/AUC. It is fixed before the GPAT pass; any change is an amendment made before access.

**F8. Process control.**
- GPAT tooling reads paths through an allowlist that excludes F1 paths.
- GPAT milestone audits record that no F1 path was opened.

## 5. Future evaluation protocol: recommendation

Two populations are available.

**(a) The existing TEST split (exposed).** It is acceptable for GPAT evaluation, labelled **"previous-work-exposed, GPAT-design-frozen-pre-exposure"**, provided F1–F8 hold. In favour:
- GPAT's design, hypotheses and statistics were frozen before exposure (§1);
- the split was never used for training or selection;
- comparing against the already frozen baseline predictions is exactly the paired design of spec §18.

The residual risk comes from the post-exposure decisions (R-C1 … R-C4). Those must be disclosed and minimised.

**(b) A genuinely untouched held-out population.** For the **strongest final GPAT claims** (H3 downstream utility, §1.1 contribution claim), an evaluation population that nobody has seen results on removes the residual risk entirely. The current pool has **no untouched subjects**: all three datasets are fully allocated 70/15/15. An untouched population therefore needs new data, for example:
- additional subjects or sessions of the same datasets, if they exist outside the frozen inventory;
- an external FAS dataset evaluated as a separately named protocol (not the within-pool main result; spec §3.5 forbids altering v1).

This requires owner decisions on data availability, licensing, preprocessing parity and protocol naming. All of it must be fixed before any GPAT result exists.

**Recommendation:**
1. Adopt F1–F8 now.
2. Pre-register (a) as the primary GPAT evaluation, with full disclosure of the exposure.
3. Decide (b) **before** GPAT bank generation. If the owner adopts (b), it becomes a confirmatory population evaluated once, with the paper claim conditioned on it. If (b) is not adopted, the paper states plainly that the final GPAT evaluation used a TEST split whose previous-work results were seen before the open GPAT decisions were made.

The authority draft is `configs/amendments/gpat_future_evaluation_authority.DRAFT.yaml`.
