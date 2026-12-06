# GPAT Phase 3A + 3B: Documentation Correction Notice v1.1

**Status:** POST_TEST_EXPLORATORY_TRAIN_ONLY. Documentation correction only.

**Date:** 2026-12-06.

**Supersedes:** the *text* of report v1.0 (commit `1b34bfe`, run `P3AB-20261206-r1`).

**What did not change.**
- No experiment was re-run.
- No table T01–T23 and no figure changed.
- No measured number changed.
- No design status or recommendation changed.
- No production GPAT file, frozen configuration or draft authority was touched.
- No TEST or VAL data was accessed, and Phase 3C was not started.

**How v1.0 is preserved.**
- Every v1.0 file stays byte-identical at its original path: `reports/`, `tables/T24–T26`, `tables/TABLE_DICTIONARY.csv`, `audit/EXPERIMENT_REGISTRY.json`, `audit/ENVIRONMENT_LOCK.json`, `audit/PHASE3_INDEPENDENT_AUDIT.*`.
- These files still verify against `audit/EVIDENCE_SHA256.txt`.
- All v1.1 outputs are written only under `corrections/v1.1/`.

## Corrections

### C1 — Frozen H1 terminology

**v1.0 (Chapter 2):**
> H1 (frequency locality). Presentation-attack artefacts concentrate in high spatial frequencies. Bona fide and spoof faces should therefore differ more in the detail bands than in LL.

**v1.0 (T24, RQ12):**
> H1 (HF locality) is not supported …

**Correction.**
- The frozen H1 (specification §1) is: "H1 — Target preservation: GPAT has higher target identity similarity and lower geometric/topological drift than unconstrained full-image conversion methods."
- It concerns target identity and geometry preservation. It does not assume that spoof artefacts reside in high-frequency bands.

**v1.1.**
- Chapter 2 quotes the frozen H1–H6 verbatim.
- Chapter 2 states that Phase 3A/B tests none of them, and describes how the parameterisation analysis relates to H1, H2 and H5.
- The Phase 3 working questions are renamed W1–W7. Their content is unchanged. The former "H1" frequency-locality question is now W1.
- T24 RQ12 now reads "Working question W1 … not the frozen H1 …".

### C2 — P3.07 and P3.11

**v1.0 registry (T25):**
- P3.07 was recorded as NOT_APPLICABLE, "numbering gap kept as given".
- P3.11 was not listed.

**v1.1:**
- P3.07 and P3.11 are **DEFERRED_TO_PHASE3C**, per the owner closure instruction of 2026-12-06. Neither was executed.
- Phase 3C has not been started.
- The registry is in `corrections/v1.1/audit/EXPERIMENT_REGISTRY.json`, and T25 in `corrections/v1.1/tables/`.

### C3 — P3.08-REAL

**v1.0:** NOT_APPLICABLE.

**v1.1:** **UNSUPPORTED**, with the same evidence as before. Registered real live/spoof residual ground truth is unavailable: TRAIN spoof captures are re-acquisitions, not pixel-registered to a bona fide frame. The experiment remains unexecuted.

### C4 — Scope of the 62.7% unreachable energy

**v1.0:** "the mean library residual loses [[lib_ll_mean]] of its energy", "the LL lock excludes [[lib_ll_mean]] of library residual energy".

**v1.1:** every occurrence states that [[lib_ll_mean]] is the mean LL energy share of the **designed synthetic residual library** ([[lib_n]] residual shapes). It is not an estimate of the LL share of real presentation-attack artefacts, which was not measured.

### C5 — Summary-feature leakage vs learned-encoder leakage

**v1.0:** "HF cues look like domain shortcuts", together with the artifact-encoder assessment.

**v1.1:** the dataset-identity AUC ([[id_hf]]) and the cross-domain inversion ([[x_lodo_msu_hf]]) are stated to be properties of **hand-crafted band summary statistics**. They are not equivalent to leakage in GPAT's learned artifact encoder, which was not trained or probed. Encoder-level leakage remains a Phase 3C question (P3.11, DEFERRED_TO_PHASE3C). The design status of the artifact-encoder input is unchanged: REQUIRES_FURTHER_INVESTIGATION.

### C6 — Execution history (completeness)

**v1.0 Chapter 18:** "Two smoke launch failures …".

**v1.1, from the original launch records:**
- **Three smoke launches failed:**
  - attempt 0: YAML quoting;
  - attempt 1: frame hash vs face hash in the allowlist identity check;
  - `smoke_r1b`, exit code 1: figure heatmap `KeyError`.
- **The protocol YAML was frozen before the smoke run.** The smoke freeze is at 13:57:22Z, and its SHA-256 is identical to the full-run freeze at 14:21:29Z.
- **Code changed between the two freezes.** The changes were the firewall identity check, the creation of the table, figure and audit builders, and a performance rewrite of the metric computation. The reference implementation was retained, together with an equality unit test.

### C7 — Environment lock

**v1.0:** `audit/ENVIRONMENT_LOCK.json` records the preflight package freeze.

**v1.1** (`corrections/v1.1/audit/ENVIRONMENT_LOCK.json`):
- verifies that preflight freeze against the live venv;
- lists the packages added afterwards for PDF rendering (`post_preflight_package_delta`);
- discloses that the venv inherits the host conda environment `gpat-m7-gpu` (`--system-site-packages`), so the environment is not hermetic.

### C8 — Research diary

- No continuous research diary was maintained during execution.
- The closure instruction refers to eight diary files requested in a supplementary prompt. No such prompt is present in any session transcript of this project, and the file names are unknown.
- Nothing was fabricated:
  - original records are inventoried in `closure/ORIGINAL_RECORDS_MANIFEST.json`;
  - a chronology labelled RETROSPECTIVE_RECONSTRUCTION was built from timestamps, logs, artifacts and the session transcript (`closure/RETROSPECTIVE_EXECUTION_CHRONOLOGY.md`, `closure/RETROSPECTIVE_COMMAND_LOG.csv`);
  - the gap is recorded in `closure/DIARY_COMPLETENESS_AUDIT.md`.
