# GPAT-TransferBench v1.0 — M12 proposed future GPAT evaluation authority (DRAFT)

| Field | Value |
|---|---|
| Status | **DRAFT_PENDING_OWNER_APPROVAL**. Every `authorizes` flag is false. |
| Machine-readable record | `configs/amendments/gpat_future_evaluation_authority.DRAFT.yaml` |
| Depends on | `configs/amendments/gpat_m12_design_freeze.DRAFT.yaml`, which must become OWNER_APPROVED_ACTIVE first |
| Previous-work reference | M11 closure `01b2b98` and backup `0c6df42`. The 24 frozen baseline TEST score files are the fixed comparison records: never retrained, re-inferred, re-thresholded or re-selected. |

## Populations

- **P1, the existing v1 TEST split** (379 videos, 3027 frames). It is the primary GPAT evaluation population and is labelled `PREVIOUS_WORK_EXPOSED__GPAT_DESIGN_FROZEN_PRE_EXPOSURE` in every report.
- **P2, an untouched confirmatory population.** Its identity is to be decided by the owner, because no untouched subjects remain in the v1 pool. If adopted, it must be identified, preprocessed with the frozen pipeline and sealed **before any GPAT bank is generated**. It is a separately named protocol, because v1 may not be altered (spec §3.5).

## Activation preconditions

These are listed in the record; in summary:
1. The design freeze is active, and its check passes.
2. The post-exposure change register is complete and TRAIN/VAL-justified.
3. Every listed GPAT run is complete, VAL-selected and independently audited.
4. The evaluation list is frozen before TEST access.
5. The evaluator is qualified by a bit-identical VAL replay, as in M11.
6. The firewall audit is clean.
7. A decision on P2 is recorded.
8. Owner rulings OPEN-1 … OPEN-6 are resolved.

## Execution rules

- Exactly one TEST inference per frozen GPAT detector, recorded in an exactly-once ledger.
- No interim looks.
- The frozen VAL min-ACER threshold is used, with no refit.
- The previous-work comparison uses the stored M11 predictions only.

## Analysis plan

The plan is spec §18, fixed before exposure:
- **Primary metrics:** video ACER, AUC and EER, reported over 3 seeds as mean ± SD.
- **Intervals:** subject-level cluster bootstrap with 10,000 resamples, using the M11 R2 units.
- **Paired comparison:** a paired cluster bootstrap of ΔACER and ΔAUC, GPAT-B0 against each track-A binary baseline, on identical TEST videos.
- **Multiplicity:** Holm–Bonferroni over that family.
- **Effect sizes:** absolute ΔACER in percentage points, and ΔAUC.
- **Wording:** "better" is used only when the paired analysis supports it; otherwise "numerically lower/higher".

## Open owner rulings

These must be resolved before activation, because spec §18 does not settle them:

| ID | Question |
|---|---|
| OPEN-1 | How seeds enter the paired comparison: per-seed pairs, all 3 × 3 pairs, or seed-averaged video scores |
| OPEN-2 | The bootstrap p-value definition used for Holm |
| OPEN-3 | Holm family membership: the six track-A baselines (recommended), or also E00 |
| OPEN-4 | DINOv3 secondary evaluator: execute it, or amend the scope |
| OPEN-5 | P2 untouched confirmatory population: adopt or decline |
| OPEN-6 | Scope and sequencing of the spec matrix (about 150 single-GPU-days) |

## Disclosure text (to appear in every GPAT result)

> The GPAT design, hypotheses and analysis plan were frozen before any TEST result existed (boundary 1af2c32). The previous-work TEST results on the same split were viewed before the remaining GPAT development decisions; those decisions are listed in the post-exposure change register.
