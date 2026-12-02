"""M11 TEST-evaluator qualification record (laptop, stdlib). Assembles committed evidence into one gate record.

    python3 tools/m11_qualification_record.py

Since the owner rulings R1-R7 (configs/amendments/m11_test_owner_rulings.yaml) the record is written to
outputs/audit/M11_PRETEST/ (the earlier outputs/audit/M11_PREP/M11_TEST_EVALUATOR_QUALIFICATION.json is a historical
snapshot of the pre-ruling source). Gates Q01-Q14 keep their earlier strength (Q10 now expects the 12 tables of the
ruled report); Q15-Q18 are added for R2, the rulings record and R8.

Inputs (all under outputs/audit/M11_PRETEST/):
  M10_CLOSURE_VERIFICATION.json                independent closure verification (status must be VERIFIED)
  test_logs/RESULTS.json                       commands, exit codes and log SHA256 of the qualification test runs
  host/val_replay_compare.json                 tools/m11_val_replay_compare.py on the GPU host
  host/val_replay_output_audit.json            tools/m11_test_output_auditor.py --split VAL on the replay outputs
  host/val_replay_report/REPORT_MANIFEST.json  tools/m11_test_report.py --split VAL dry run (tables + figures)
  host/val_replay_provenance/<G>_seed<S>.json  provenance.json of each replay (evaluator source hashes used)
  M11_CHECKPOINT_BACKUP_PLAN.json              read-only re-hash of the 24 source checkpoints (after the replays)
  host/bank_recheck.json                       tools/m11_bank_recheck.py: all 21 banks re-verified (pixels)
Writes M11_TEST_EVALUATOR_QUALIFICATION.{json,md} and _SHA256.txt. Status M11_TEST_EVALUATOR_QUALIFIED only if every
gate passes, otherwise M11_TEST_EVALUATOR_NOT_QUALIFIED with the failing gates.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gpatbench.downstream import m11_test_runner as RUN  # noqa: E402

P = ROOT / "outputs/audit/M11_PRETEST"
INVENTORY_SHA256 = "0fce8f6e4e5d334d2bd81692256ee5f208f24b0e7b0be9290fa4fe57ca8a31ce"


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(rel):
    p = P / rel
    return json.loads(p.read_text()) if p.is_file() else None


def main() -> int:
    code = RUN.code_sha256(ROOT)
    V = load("M10_CLOSURE_VERIFICATION.json")
    T = load("test_logs/RESULTS.json")
    C = load("host/val_replay_compare.json")
    A = load("host/val_replay_output_audit.json")
    R = load("host/val_replay_report/REPORT_MANIFEST.json")
    B = load("M11_CHECKPOINT_BACKUP_PLAN.json")
    K = load("host/bank_recheck.json")
    RUL = json.loads((ROOT / RUN.OWNER_RULINGS).read_text())
    R8 = load("R8_BACKUP_VERIFICATION.json")
    provs = sorted((P / "host/val_replay_provenance").glob("*.json"))
    freeze = subprocess.run([sys.executable, str(ROOT / "tools/m11_freeze_evaluation_inputs.py"), "--check"],
                            capture_output=True, text=True)
    g = {
        "Q01_m10_closure_independently_verified": bool(V) and V["status"] == "M10_CLOSURE_INDEPENDENTLY_VERIFIED"
        and V["runs_verified"] == 24,
        "Q02_inputs_frozen_and_rederived": freeze.returncode == 0 and "IDENTICAL" in freeze.stdout
        and sha(ROOT / RUN.INPUTS) == INVENTORY_SHA256,
        "Q03_metric_fixture_tests_pass": bool(T) and T["suites"].get("metric_qualification", {}).get("rc") == 0,
        "Q04_firewall_negative_tests_pass": bool(T) and T["suites"].get("test_firewall", {}).get("rc") == 0,
        "Q05_cpu_inference_path_tests_pass": bool(T) and T["suites"].get("inference_cpu", {}).get("rc") == 0
        and T["suites"]["inference_cpu"].get("skipped", 1) == 0,
        "Q06_closure_verifier_tests_pass": bool(T) and T["suites"].get("closure_verifier", {}).get("rc") == 0,
        "Q07_val_replay_bitwise_24": bool(C) and C["status"] == "VAL_REPLAY_BITWISE_IDENTICAL_24_OF_24",
        "Q08_replay_used_this_source": len(provs) == 24 and all(
            json.loads(p.read_text())["evaluator_code_sha256"] == code for p in provs),
        "Q09_independent_output_audit_val_replay": bool(A) and A["status"] == "PASS" and A["runs_passed"] == 24
        and A.get("report_audit", {}).get("ok") is True and len(A["report_audit"]["gates"]) == 4,
        "Q10_report_dry_run_tables_and_figures": bool(R) and R["label"] == "VAL_REPLAY_QUALIFICATION_NON_SCIENTIFIC"
        and len([k for k in R["outputs_sha256"] if k.endswith(".csv")]) == 12
        and "bootstrap_replicates.parquet" in R["outputs_sha256"] and R["bootstrap_fail_closed_cells"] == []
        and len([k for k in R["outputs_sha256"] if k.startswith("figures/")]) == 10 and R["evaluator_code_sha256"] == code,
        "Q11_source_checkpoints_unchanged": bool(B) and B["all_match"],
        "Q12_no_active_test_authority": not (ROOT / RUN.AUTHORITY_ACTIVE).exists(),
        "Q14_all_21_banks_unchanged": bool(K) and K["status"] in ("ALL_21_BANKS_UNCHANGED",
                                                                   "ALL_21_BANK_MANIFESTS_UNCHANGED")
        and K["banks_verified"] == 21,
        "Q15_bootstrap_tests_pass": bool(T) and T["suites"].get("bootstrap", {}).get("rc") == 0
        and T["suites"]["bootstrap"].get("skipped", 1) == 0,
        "Q16_owner_rulings_bound": RUL["status"] == "OWNER_APPROVED" and RUL["approved"] is True
        and RUL["bindings"]["evaluation_inputs"]["sha256"] == INVENTORY_SHA256
        and RUL["bindings"]["frozen_metric_implementation"]["sha256"] == sha(ROOT / "gpatbench/downstream/metrics.py")
        and RUL["rulings"]["R9_activation"] == "NOT_ACTIVE" and RUL["authorizes"]["test_access"] is False,
        "Q17_r8_backup_independently_verified": bool(R8) and R8["status"] == "R8_BACKUP_VERIFIED"
        and R8["files_hashed"] == 24 and all(R8["checks"].values()),
        "Q18_report_bound_to_rulings": bool(R) and R.get("owner_rulings_sha256") == sha(ROOT / RUN.OWNER_RULINGS),
        "Q13_full_regression_no_new_failures": bool(T) and T.get("regression", {}).get("new_failures") == [],
    }
    ok = all(g.values())
    rec = {"record": "M11_PRETEST_EVALUATOR_QUALIFICATION", "schema": "m11_test_evaluator_qualification_v2",
           "status": "M11_PRETEST_EVALUATOR_QUALIFIED" if ok else "M11_PRETEST_EVALUATOR_NOT_QUALIFIED",
           "scope": "synthetic fixtures + authorized non-TEST evidence (VAL replay); TEST never accessed",
           "gates": g, "failed": sorted(k for k, v in g.items() if not v),
           "evaluator_code_sha256": code,
           "evidence_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sorted(P.rglob("*")) if p.is_file()
                               and "M11_TEST_EVALUATOR_QUALIFICATION" not in p.name and p.suffix in (".json", ".log", ".csv", ".png", ".txt", ".md")},
           "val_replay": None if not C else {k: C["runs"][k]["logit_mismatches"] for k in sorted(C["runs"])},
           "tests": T}
    (P / "M11_TEST_EVALUATOR_QUALIFICATION.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    md = ["# M11 pre-TEST evaluator qualification (owner rulings R1-R7)\n", f"Status: **{rec['status']}**\n",
          "Synthetic fixtures and authorized non-TEST evidence only. TEST was never accessed.\n", "| Gate | Result |",
          "|---|---|"] + [f"| `{k}` | {'PASS' if v else 'FAIL'} |" for k, v in g.items()]
    if T:
        md += ["", "## Test runs", "", "| Suite | Command | Tests | Exit |", "|---|---|---|---|"]
        md += [f"| {k} | `{v['command']}` | {v.get('ran')} ({v.get('skipped', 0)} skipped) | {v['rc']} |"
               for k, v in T["suites"].items()]
    (P / "M11_TEST_EVALUATOR_QUALIFICATION.md").write_text("\n".join(md) + "\n")
    (P / "M11_TEST_EVALUATOR_QUALIFICATION_SHA256.txt").write_text(
        "".join(f"{sha(P / n)}  {(P / n).relative_to(ROOT)}\n" for n in ("M11_TEST_EVALUATOR_QUALIFICATION.json",
                                                                       "M11_TEST_EVALUATOR_QUALIFICATION.md")))
    print(json.dumps({"status": rec["status"], "failed": rec["failed"]}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
