"""M11: build the previous-work TEST evaluation authority FINAL_DRAFT (never the ACTIVE authority).

    python3 tools/m11_test_authority_draft.py [--check]

The first DRAFT (configs/amendments/m11_previous_work_test_evaluation_authority.DRAFT.yaml, ffe3aa6) is kept unchanged as
history; after the owner rulings R1-R7 this tool writes the separately versioned
configs/amendments/m11_previous_work_test_evaluation_authority.FINAL_DRAFT.yaml (JSON content; deterministic, so
--check re-derives it byte for byte). It binds the frozen evaluation-input inventory, the qualified evaluator source
(SHA256 of every file the ACTIVE gate re-checks), the qualification record, the frozen metric/preprocessing
authorities and the open owner rulings. This tool can only write the DRAFT path; activation is an owner act: commit
configs/amendments/m11_previous_work_test_evaluation_authority.yaml with status OWNER_APPROVED_ACTIVE, approved true,
authorizes.test_evaluation true, the rulings R1-R9 recorded, and every binding unchanged.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gpatbench.downstream import m11_test_runner as RUN  # noqa: E402

DRAFT = RUN.AUTHORITY_FINAL_DRAFT
QUAL = "outputs/audit/M11_PRETEST/M11_TEST_EVALUATOR_QUALIFICATION.json"
R8_VERIFY = "outputs/audit/M11_PRETEST/R8_BACKUP_VERIFICATION.json"
AUDIT_TOOLS = ("tools/m11_test_output_auditor.py", "tools/m11_m10_closure_verifier.py", "tools/m11_val_replay_compare.py",
               "tools/m11_freeze_evaluation_inputs.py", "tools/m11_test_authority_draft.py",
               "tools/m11_qualification_record.py", "tools/m11_bank_recheck.py", "tools/m11_checkpoint_backup.py",
               "tools/m11_backup_verifier.py", "tools/m11_bootstrap_schema_probe.py")
BOOTSTRAP = [False]
RUN_ENV = ("env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 "
           "PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 "
           "~/workdir/envs/gpat-m8-downstream/bin/python -B")


def sha(p) -> str:
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def build() -> dict:
    inv = json.loads((ROOT / RUN.INPUTS).read_text())
    q = json.loads((ROOT / QUAL).read_text())
    rul = json.loads((ROOT / RUN.OWNER_RULINGS).read_text())
    r8 = json.loads((ROOT / R8_VERIFY).read_text())
    if q.get("evaluator_code_sha256") != RUN.code_sha256(ROOT) or q.get("status") != "M11_PRETEST_EVALUATOR_QUALIFIED" \
            and not BOOTSTRAP[0]:
        raise SystemExit("the qualification record was built for a different evaluator source")
    order = [(g, s) for s in (42, 1337, 2026) for g in ("E00", "E01", "E02", "E03", "E04", "E05", "E06b", "E06c")]
    runs = {(r["group"], r["detector_seed"]): r for r in inv["runs"]}
    fc = inv["frozen_configuration"]
    return {
        "schema_version": "m11_previous_work_test_evaluation_authority_v1",
        "record": "M11_PREVIOUS_WORK_TEST_EVALUATION_AUTHORITY",
        "status": "FINAL_DRAFT_NOT_ACTIVE",
        "supersedes_draft": {"path": RUN.AUTHORITY_DRAFT, "sha256": sha(RUN.AUTHORITY_DRAFT),
                             "note": "kept unchanged; its evaluator-source binding predates the R1-R7 changes"},
        "approved": False,
        "authorizes": {"test_evaluation": False, "test_manifest_read": False, "test_inference": False,
                       "training_or_tuning": False, "threshold_refit": False, "checkpoint_or_seed_reselection": False,
                       "dinov3": False, "gpat": False},
        "activation": "owner only (R9, a separate decision): commit configs/amendments/m11_previous_work_test_evaluation_"
                      "authority.yaml with this content, status OWNER_APPROVED_ACTIVE, approved true, authorizes."
                      "test_evaluation / test_manifest_read / test_inference true (all other authorizes keys false) and "
                      "every binding unchanged. Before opening anything the evaluator re-verifies "
                      "bindings.evaluation_inputs, bindings.owner_rulings and bindings.evaluator_source.code_sha256 "
                      "against the files on disk.",
        "scope": "one TEST evaluation of each of the 24 frozen ResNet-18 detectors (E00 and the seven previous-work "
                 "baselines x seeds 42/1337/2026); no DINOv3, no GPAT, no training, no tuning",
        "output_root": RUN.TEST_OUTPUT_ROOT,
        "output_policy": "created by the evaluator only (create-only, mode 0700) on the M10 HDD filesystem UUID "
                         "608647d2-9cb0-45b0-b999-73c080ba909b, separate from the detector and bank roots; "
                         "<root>/<group>/seed_<seed>/ is created exclusively, so a detector can be evaluated once; "
                         "outputs are never deleted, overwritten or re-generated",
        "bindings": {
            "m10_closure": inv["m10_closure"],
            "evaluation_inputs": {"path": RUN.INPUTS, "sha256": sha(RUN.INPUTS)},
            "owner_rulings": {"path": RUN.OWNER_RULINGS, "sha256": sha(RUN.OWNER_RULINGS), "rulings": rul["rulings"]},
            "bootstrap_protocol": rul["R2_bootstrap_protocol"],
            "r8_checkpoint_backup": {"status": r8["status"], "verification": R8_VERIFY, "verification_sha256": sha(R8_VERIFY),
                                     "dest": r8["dest"], "dest_filesystem_uuid": r8["dest_uuid"],
                                     "manifest_sha256": r8["manifest_sha256"], "files": r8["files_hashed"],
                                     "total_bytes": r8["total_bytes"]},
            "evaluator_source": {"files": list(RUN.EVALUATOR_CODE_FILES), "code_sha256": RUN.code_sha256(ROOT)},
            "audit_tools_sha256": {p: sha(p) for p in AUDIT_TOOLS},
            "qualification_record": {"path": QUAL, "sha256": sha(QUAL), "status": q["status"]},
            "frozen_metric_definitions": {
                "spec": "docs/spec/spec_extracted_text.txt sections 15, 16, 18, 19, 20, 22.2",
                "spec_sha256": sha("docs/spec/spec_extracted_text.txt"),
                "evaluator_contract": fc["evaluator_contract"],
                "contract_decisions_used": {k: fc["evaluator_contract_decisions"][k] for k in
                                            ("D2_eval_preprocessing", "D3_target_and_score", "D4_decision_operator",
                                             "D7_eer_convention", "D8_positive_class_secondary",
                                             "D9_frame_level_threshold", "D10_siwmv2_raw_coverage")},
                "owner_decisions": fc["owner_decisions"],
                "metric_module": {"path": "gpatbench/downstream/metrics.py",
                                  "sha256": sha("gpatbench/downstream/metrics.py"),
                                  "unchanged_since_m10": sha("gpatbench/downstream/metrics.py")
                                  == inv["detector_source"]["code_sha256"]["gpatbench/downstream/metrics.py"]}},
            "frozen_preprocessing": {
                "rule": "D2 RESIZE_FULL_BICUBIC: PIL 256x256 RGB face (M2 SHA256 verified before decoding) -> "
                        "resize [224, 224] BICUBIC -> to_tensor -> Normalize(ImageNet); resnet_runner.eval_transform, "
                        "byte-identical to the M10 detector source",
                "inference": "science_runner._predict under the O1 policy (CUDA autocast float16, logits.float(), "
                             "p_frame = sigmoid in float64), batches of 64 in ascending sample_id order, 8 decode "
                             "threads (draws nothing random) -- the exact path that produced the frozen VAL scores",
                "resnet_runner_sha256": sha("gpatbench/downstream/resnet_runner.py"),
                "science_runner_sha256": sha("gpatbench/downstream/science_runner.py"),
                "precision_pin": fc["precision_pin"]},
            "dataset_split_authority": inv["dataset_split_authority"],
            "experiment_matrix": {"groups": ["E00", "E01", "E02", "E03", "E04", "E05", "E06b", "E06c"],
                                  "seeds": [42, 1337, 2026], "excluded": {"E06a": "superseded by A1",
                                                                          "E07a/E07b/E07c": "A9 scope exclusion",
                                                                          "E08-E11": "GPAT owner-paused"}},
            "track_labels": inv["method_and_track_labels"],
            "reporting_view": inv["reporting_view"],
            "environment": inv["environment"],
            "frozen_detectors": [{k: runs[(g, s)][k] for k in ("group", "detector_seed", "track_id", "selected_epoch",
                                                              "checkpoint_path", "checkpoint_file_sha256",
                                                              "checkpoint_state_sha256", "frozen_val_threshold_hex",
                                                              "frozen_val_threshold")} for g, s in order]},
        "execution_plan": {
            "order": "O5 seed-major: seed 42 E00..E06c, then 1337, then 2026; one evaluation process at a time",
            "per_detector": [f"cd <exec clone at the activation commit> && {RUN_ENV} tools/run_m11_test_eval.py "
                             f"--mode test --group {g} --seed {s} --runtime-root ~/workdir/GPAT_TransferBench_runtime"
                             for g, s in order],
            "once_only": "exactly one invocation per frozen detector; the output directory is create-only. A run that "
                         "fails before scores.parquet is written stops the plan and is reported to the owner (a retry "
                         "needs an owner ruling, because TEST faces may have been read). A run that fails after "
                         "scores.parquet is written is never re-inferred: metrics may only be recomputed from the "
                         "persisted scores after an owner ruling",
            "no_peeking": "the CLI prints only status, frame and video counts; no TEST metric is displayed or "
                          "inspected until all 24 evaluations have completed and the independent output audit passes",
            "after_all_24": [f"{RUN_ENV} tools/m11_test_output_auditor.py --split TEST --out <audit json>  (must PASS "
                             "24/24 before the report is built)",
                             f"{RUN_ENV} tools/m11_test_report.py --split TEST --out <report dir>  (tables, R2 "
                             "bootstrap CIs per seed, A01 appendix, figures; from the saved scores only)",
                             f"{RUN_ENV} tools/m11_test_output_auditor.py --split TEST --report-dir <report dir> --out "
                             "<audit json>  (independent R2 re-derivation; must PASS before any result is reported)"],
            "checkpoint_integrity": "each checkpoint's SHA256 is verified on the exact bytes deserialized; the 24 "
                                    "checkpoint files are re-hashed before the first and after the last evaluation",
        },
        "constraints": ["TEST is read only by tools/run_m11_test_eval.py --mode test under this authority",
                        "no training, fine-tuning, threshold fitting, calibration or seed/checkpoint selection on TEST",
                        "the frozen VAL threshold of each detector is applied once (spoof iff video score >= threshold)",
                        "no second TEST pass of any detector; no TEST-based debugging of preprocessing",
                        "E06b stays in its own B_NATIVE_FULL_SECONDARY table; E04 CONTROLLED_ADAPTATION and E05 "
                        "near-collapse disclosures are carried into every report",
                        "RAW-MATCHED is the primary view; no QUALITY-MATCHED TEST number exists in this stage",
                        "no 'better' claim without the spec 18 CI/pairwise analysis; use 'numerically lower/higher'"],
        "reproduction": {"exec_clone": "a clean clone fast-forwarded to the activation commit (git status empty)",
                         "environment": inv["environment"],
                         "env_command_prefix": RUN_ENV,
                         "recorded_per_run": "provenance.json: git head, environment, GPU, precision policy, "
                                             "determinism record, evaluator source SHA256, checkpoint hashes, "
                                             "scores SHA256, start/end UTC"},
        "independent_audit": {"tool": "tools/m11_test_output_auditor.py (imports nothing from gpatbench)",
                              "gates": "O01-O08 (outputs, provenance vs inventory, score rows, every video/subgroup/"
                                       "frame metric recomputed independently, predictions consistency, firewall)",
                              "required_status": "PASS 24/24 before any TEST result is reported"},
        "owner_rulings": {"R1": "A_SAME_AS_VAL", "R2": "approved bootstrap protocol (bindings.bootstrap_protocol)",
                          "R3": "A_NA_FAIL_CLOSED", "R4": "A_INCLUDE_AS_NON_PRIMARY_DIAGNOSTIC",
                          "R5": "DESCRIPTIVE_CROSS_TRACK_DIAGNOSTIC_ONLY", "R6": "NOT_APPLICABLE_PREVIOUS_WORK_ONLY",
                          "R7": "RAW_MATCHED_ONLY_CURRENT_STAGE", "R8": r8["status"], "R9": "PENDING_OWNER_ACTIVATION"},
        "activation_prerequisites": ["owner R9 decision", "exec clone at the activation commit, clean",
                                     "checkpoint hashes re-verified immediately before the first evaluation",
                                     "GPU free-memory floor and no concurrent detector process at launch"],
    }


def render(d: dict) -> str:
    return json.dumps(d, indent=1, sort_keys=True) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--bootstrap", action="store_true")
    a = ap.parse_args(argv)
    BOOTSTRAP[0] = a.bootstrap
    rec = build()
    text = render(rec)
    p = ROOT / DRAFT
    if a.check:
        ok = p.is_file() and p.read_text() == text
        print(json.dumps({"check": "IDENTICAL" if ok else "DIFFERS"}))
        return 0 if ok else 1
    if rec["bindings"]["qualification_record"]["status"] != "M11_PRETEST_EVALUATOR_QUALIFIED" and not a.bootstrap:
        print("refused: the evaluator is not qualified (use --bootstrap only to create the initial DRAFT that the "
              "qualification tests read)", file=sys.stderr)
        return 2
    p.write_text(text)
    print(json.dumps({"written": DRAFT, "sha256": hashlib.sha256(text.encode()).hexdigest()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
