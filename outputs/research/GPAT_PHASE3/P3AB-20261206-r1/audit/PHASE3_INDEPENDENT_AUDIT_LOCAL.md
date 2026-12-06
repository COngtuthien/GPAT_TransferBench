# GPAT Phase 3A/B independent audit (local)

Overall: **PASS** (10/10 checks pass)

| ID | Check | Status | Evidence |
|---|---|---|---|
| L01 | Local workstation: protected production/frozen paths have no uncommitted modification | PASS | {"porcelain": ""} |
| L02 | Local production GPAT modules equal the recorded boundary hashes | PASS | {"mismatch": {}} |
| A07 | All 26 required tables present, non-empty, dictionary-consistent | PASS | {"problems": []} |
| A08 | Required metrics finite or explicitly unavailable | PASS | {"t10_nonfinite_auc": 0, "t23_nan_delta": 0, "t23_insufficient_support_rows": 0, "unexplained_nan_ci": 0} |
| A10 | All 23 figures registered with PNG+PDF; plotting data hashes match; spot checks vs tables | PASS | {"problems": []} |
| A11 | Bounds re-verified against assumptions: all T03 checks PASS, stress values within closed-form bounds; Haar bound (1.5 alpha) not transferred to other bases; nesting monotonicity | PASS | {"t03_failures": [], "haar_linf_gain_is_1.5": "True", "non_haar_gains_differ": true, "level_monotone": true} |
| A12 | Every mandatory experiment has an honest status backed by its outputs and stage records | PASS | {"problems": [], "stages": {"attack": "COMPLETED", "freq": "COMPLETED", "firewall": "COMPLETED", "probes": "COMPLETED", "wavelets": "COMPLETED", "preflight": "COMPLETED", "approx": "COMPLETED", "numerical": "COMPLETED", "math": "COMPLETED", "posthoc_shift_seam": "COMPLETED", "features": "COMPLETED", |
| A13 | Every quantitative claim in the report re-derives from its source table | PASS | {"n_claims": 273, "problems": []} |
| A14 | Evidence hash manifest re-verifies (no post-hoc edits); results trace to run outputs | PASS | {"n_entries": 189, "mismatch": [], "restricted_not_synced_by_policy": 4} |
| A15 | No exploratory finding presented as an approved frozen-design change; decision matrix uses only the allowed vocabulary | PASS | {"forbidden_phrases": [], "recommendation_values_used": ["CANDIDATE_FOR_SEPARATE_EXTENSION", "INSUFFICIENT_EVIDENCE", "INVESTIGATE_FURTHER", "KEEP_FOR_FROZEN_REFERENCE"]} |
