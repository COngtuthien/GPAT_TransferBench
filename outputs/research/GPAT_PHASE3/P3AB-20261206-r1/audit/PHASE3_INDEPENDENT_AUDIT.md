# GPAT Phase 3A/B independent audit (host)

Overall: **PASS** (17/17 checks pass)

| ID | Check | Status | Evidence |
|---|---|---|---|
| A01 | Protected production/frozen/manifest files unchanged during the run | PASS | {"n_files": 91, "changed": [], "git_porcelain": ""} |
| A02 | Production GPAT modules identical to the pre-TEST boundary 1af2c32 blobs; frozen configs untouched | PASS | {"mismatches": {}, "n_frozen_files_checked": 40} |
| A03 | Run root isolated (no symlinks; outside the production run roots) | PASS | {"symlinks": [], "run_root": "/media/ext_data/student20261_gpat_phase3/runs/P3AB-20261206-r1"} |
| A03b | Historical runtime outputs (runs/, qualification/) unchanged: identical path/size/mtime listing before vs after | PASS | {"n_files": 87527, "differences": []} |
| A05 | Allowlist is a subset of split_v1 TRAIN, hash matches the recorded value | PASS | {"allowlist_rows": 14467, "train_rows": 14467, "is_full_train": true} |
| A04 | Every logged image access is an allowlisted TRAIN sample; no rejected access in the real run; features/backgrounds within allowlist | PASS | {"reads": 14869, "non_allowlisted_reads": 0, "rejections": 0, "feature_rows": 14467, "backgrounds_live_train": true} |
| A04b | Firewall negative tests (synthetic fixtures) all behave as specified | PASS | {"cases": 12} |
| A06 | Diagnostic CV folds: every allocation group in exactly one fold; both classes in every held-out fold | PASS | {"issues": [], "n_scope_seed": 12} |
| A09 | Aggregates match underlying records (video means, T05, Cliff deltas re-derived, T10 from T11, T19 from coefficients, E_min formula) | PASS | {"video_mean_err": 0.0, "T05_err": 9.367506770274758e-17, "cliffs_delta_err": 6.938893903907228e-17, "T10_vs_T11_err": 3.3306690738754696e-16, "T19_err": 1.1102230246251565e-16, "E_min_rel_err": 4.111937128241321e-16} |
| A07 | All 26 required tables present, non-empty, dictionary-consistent | PASS | {"problems": []} |
| A08 | Required metrics finite or explicitly unavailable | PASS | {"t10_nonfinite_auc": 0, "t23_nan_delta": 0, "t23_insufficient_support_rows": 0, "unexplained_nan_ci": 0} |
| A10 | All 23 figures registered with PNG+PDF; plotting data hashes match; spot checks vs tables | PASS | {"problems": []} |
| A11 | Bounds re-verified against assumptions: all T03 checks PASS, stress values within closed-form bounds; Haar bound (1.5 alpha) not transferred to other bases; nesting monotonicity | PASS | {"t03_failures": [], "haar_linf_gain_is_1.5": "True", "non_haar_gains_differ": true, "level_monotone": true} |
| A12 | Every mandatory experiment has an honest status backed by its outputs and stage records | PASS | {"problems": [], "stages": {"attack": "COMPLETED", "posthoc_shift_seam": "COMPLETED", "wavelets": "COMPLETED", "preflight": "COMPLETED", "numerical": "COMPLETED", "math": "COMPLETED", "features": "COMPLETED", "allowlist": "COMPLETED", "firewall": "COMPLETED", "probes": "COMPLETED", "approx": "COMPLE |
| A13 | Every quantitative claim in the report re-derives from its source table | PASS | {"n_claims": 273, "problems": []} |
| A14 | Evidence hash manifest re-verifies (no post-hoc edits); results trace to run outputs | PASS | {"n_entries": 189, "mismatch": [], "restricted_not_synced_by_policy": 0} |
| A15 | No exploratory finding presented as an approved frozen-design change; decision matrix uses only the allowed vocabulary | PASS | {"forbidden_phrases": [], "recommendation_values_used": ["CANDIDATE_FOR_SEPARATE_EXTENSION", "INSUFFICIENT_EVIDENCE", "INVESTIGATE_FURTHER", "KEEP_FOR_FROZEN_REFERENCE"]} |
