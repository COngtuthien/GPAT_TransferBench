# M12 independent audit

Status: **PASS**

Tool: `tools/m12_analysis_auditor.py`. It does not import the analysis tool or gpatbench, and it re-derives all values from the committed M11 sources.

| Gate | Result |
|---|---|
| `A01_prior_evidence_unmodified` | PASS |
| `A02_closure_intact_24_runs_two_audits` | PASS |
| `A03_sources_match_closure_hashes` | PASS |
| `A04_manifest_rederived_from_sources` | PASS |
| `A05_document_numbers_derivable` | PASS |
| `A06_mandatory_disclosures_present` | PASS |
| `A07_no_unqualified_significance_claim` | PASS |
| `A08_drafts_inactive_and_labelled` | PASS |
| `A09_gpat_design_unchanged_since_pre_exposure_boundary` | PASS |
| `A10_no_test_scores_or_per_video_content` | PASS |
| `A11_primary_table_method_by_method` | PASS |

Manifest sha256 `d2910e98023eaa2cd0eb55ca1948440e4cd0e752ffeb5cef686f90a23b591566`. The audited document hashes are in `M12_INDEPENDENT_AUDIT.json`.
