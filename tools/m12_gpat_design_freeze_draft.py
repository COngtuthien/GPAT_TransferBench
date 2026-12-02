"""M12 GPAT design-freeze DRAFT generator (laptop, stdlib + git; read-only except its own output).

    python3 tools/m12_gpat_design_freeze_draft.py           writes configs/amendments/gpat_m12_design_freeze.DRAFT.yaml
    python3 tools/m12_gpat_design_freeze_draft.py --check   re-derives the bindings and compares with the file on disk

The pre-exposure boundary is the M11 R9 activation commit 1af2c32: it was committed before any TEST file was opened
(the M11 closure records the first TEST inference at 2026-12-02T05:45:57Z, after the commit). Every GPAT design file
tracked at that commit is hashed from the commit itself (git show) and compared with HEAD, so any post-exposure
change is detected. This tool does not train, generate or evaluate anything; the record is a DRAFT and authorizes
nothing.
"""
import fnmatch
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "configs/amendments/gpat_m12_design_freeze.DRAFT.yaml"
BOUNDARY = "1af2c32368a8e2cec23bcf8bfe8bed104197525a"
CLOSURE = "01b2b982103fa1e59c6ca48b62ba8eee1f283aa0"
PATTERNS = [
    "docs/spec/GPAT_TransferBench_v1_0_Frozen_Specification_2026.docx",
    "docs/spec/amendments/GPAT_TransferBench_v1_0_Amendment_A1_Fair_IDFree_Main_Track.md",
    "docs/spec/amendments/GPAT_TransferBench_v1_0_Amendment_A9_*.md",
    "docs/spec/amendments/GPAT_TransferBench_v1_0_Amendment_A10_*.md",
    "docs/spec/amendments/GPAT_TransferBench_v1_0_M8_Downstream_Evaluator_Contract_Owner_Approval_Addendum.md",
    "docs/spec/amendments/GPAT_TransferBench_v1_0_M10_ResNet18_Owner_Decisions_Addendum.md",
    "configs/frozen/*.yaml",
    "configs/methods/gpat_b?.yaml",
    "configs/amendments/gpat_*.yaml",
    "configs/amendments/m10_resnet18_owner_decisions.yaml",
    "configs/amendments/m8_downstream_evaluator_contract.yaml",
    "configs/execution/gpat_m7_assets_3090.yaml",
    "methods/gpat/*.py",
    "environments/gpat_m7_*.lock.json",
    "outputs/audit/M7D1_A1_ADVERSARIAL_CURRICULUM_AMENDMENT.json",
    "outputs/audit/M7D1_A1_E08_SEED42_SELECTION.json",
    "outputs/audit/M7D1_A1_E08_SEED1337_STOPPED_COLLAPSE.json",
    "outputs/audit/M7D1_GPAT_DEFERRED_FIX_BACKLOG.json",
]


def git(*a, binary=False):
    return subprocess.run(["git", "-C", str(ROOT), *a], check=True, capture_output=True, text=not binary).stdout


def bindings():
    tracked = git("ls-tree", "-r", "--name-only", BOUNDARY).splitlines()
    files = sorted({f for f in tracked for p in PATTERNS if fnmatch.fnmatchcase(f, p)})
    unmatched = [p for p in PATTERNS if not any(fnmatch.fnmatchcase(f, p) for f in tracked)]
    rows = []
    for f in files:
        at_boundary = hashlib.sha256(git("show", f"{BOUNDARY}:{f}", binary=True)).hexdigest()
        disk = ROOT / f
        at_disk = hashlib.sha256(disk.read_bytes()).hexdigest() if disk.exists() else None
        rows.append({"path": f, "sha256_at_pre_exposure_boundary": at_boundary, "sha256_head": at_disk,
                     "unchanged_since_boundary": at_boundary == at_disk})
    changed = git("diff", "--name-only", BOUNDARY, "HEAD", "--", *sorted({r["path"] for r in rows})).split()
    return rows, unmatched, changed


def record():
    rows, unmatched, changed = bindings()
    boundary_time = git("log", "-1", "--format=%cI", BOUNDARY).strip()
    return {
        "record": "GPAT_M12_DESIGN_FREEZE", "schema": "gpat_m12_design_freeze_v1",
        "status": "DRAFT_PENDING_OWNER_APPROVAL", "approved": False,
        "authorizes": {"gpat_code_change": False, "gpat_training": False, "gpat_bank_generation": False,
                       "gpat_downstream_training": False, "test_access": False, "dinov3": False},
        "human_document": "docs/spec/amendments/GPAT_TransferBench_v1_0_M12_GPAT_Design_Freeze_DRAFT.md",
        "pre_exposure_boundary": {
            "commit": BOUNDARY, "commit_time": boundary_time,
            "first_test_inference_utc": "2026-12-02T05:45:57Z",
            "evidence": "outputs/audit/M11_TEST/M11_TEST_EVALUATION_CLOSURE.json (runs[].start_utc; ledger)",
            "m11_closure_commit": CLOSURE,
            "rule": "content tracked at this commit is PRE-EXPOSURE; anything decided or changed later is "
                    "POST-EXPOSURE and must be registered as such"},
        "bound_files": rows, "bound_file_count": len(rows), "unmatched_patterns": unmatched,
        "changed_since_boundary": changed,
        "all_unchanged_since_boundary": all(r["unchanged_since_boundary"] for r in rows) and not changed,
        "preregistered_pre_exposure": {
            "hypotheses": "spec section 1 H1-H6 (verbatim in the human document)",
            "claim_rule": "spec 1.1: geometry-preserving claim only if H1, H2 and H5 are supported",
            "architecture": "spec 9 (E_art ResNet-18 12-ch, NAFResidualUNet, gamma=0, Haar L1, provenance map)",
            "losses_and_weights": "spec 10.1-10.3 with A10/M7B/M7C2a resolutions",
            "schedule": "spec 10.5 with M7D1-A1 (lambda_adv one-epoch ramp only), ATOMIC_AMP_BACKOFF_RETRY",
            "generator_selection": "spec 10.6 VAL-only SelectionScore (A10 D14 percentile rank)",
            "experiment_matrix": "spec 17 E08-E11, 17.1 A0-A5, 17.2 G0-G3 + shuffle control",
            "downstream": "spec 14 ResNet-18 frozen; 14.2 DINOv3 secondary (mandatory in spec, not yet authorized)",
            "statistics": "spec 18 (3 seeds; subject bootstrap 10k; paired bootstrap GPAT-B0 vs each binary-track "
                          "baseline; Holm-Bonferroni; effect sizes)",
            "interpretation": "spec Appendix C",
            "seed1337_investigation": "M7D1 deferred-fix backlog sections E-H (RC1 replay plan, attribution, "
                                      "hypotheses, candidate fix classes; NO BLIND HYPERPARAMETER TUNING)"},
        "post_exposure_change_register": [],
        "development_firewall": {
            "forbidden_inputs_for_any_gpat_design_or_selection_decision": [
                "outputs/audit/M11_TEST/**", "outputs/audit/M11_TEST_BACKUP/**", "outputs/audit/M12_ANALYSIS/**",
                "/media/ext_data/student20261_gpat_m11_test_eval/**",
                "/home/cong/GPAT_TransferBench_checkpoint_backup/m11_test_outputs/**",
                "any TEST row of split_v1 / M3_SPLIT_COUNTS TEST rows / any TEST frame or prediction"],
            "permitted_inputs": ["TRAIN data and labels within the track's information budget",
                                 "VAL data for the pre-registered selection rules only",
                                 "M7 TRAIN-only diagnostics and the pre-exposure backlog",
                                 "M10 TRAIN/VAL records (VAL selection evidence)"],
            "permitted_use_of_m11_results": "describing and reporting the completed previous-work experiments; "
                                            "as fixed comparison rows in a later pre-registered GPAT evaluation"},
    }


def main():
    rec = record()
    text = json.dumps(rec, indent=1, sort_keys=True) + "\n"
    if "--check" in sys.argv:
        ok = OUT.read_text() == text
        print(json.dumps({"check": "PASS" if ok else "FAIL", "files": rec["bound_file_count"],
                          "all_unchanged": rec["all_unchanged_since_boundary"]}))
        return 0 if ok else 1
    OUT.write_text(text)
    print(json.dumps({"files": rec["bound_file_count"], "all_unchanged": rec["all_unchanged_since_boundary"],
                      "unmatched": rec["unmatched_patterns"]}))
    return 0 if rec["all_unchanged_since_boundary"] and not rec["unmatched_patterns"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
