"""M11 previous-work TEST evaluation closure (laptop, stdlib). Cross-checks every committed evidence copy and writes
outputs/audit/M11_TEST/M11_TEST_EVALUATION_CLOSURE.{json,md} + _SHA256.txt.

    python3 tools/m11_test_closure.py

Evidence (outputs/audit/M11_TEST/, fetched read-only from the GPU host after the matrix):
  runs/<G>_seed<S>/{provenance,run_status,firewall_report,evaluation}.json, scores.parquet   per-detector outputs
  TEST_OUTPUT_ROOT_SHA256.txt        sha256sum of every file under the TEST output root after the report
  host_logs/                         wrapper script, commands, stdout/stderr, ledger, matrix start/end/exit
  M11_TEST_OUTPUT_AUDIT_RUNS.json    independent audit of the 24 runs (before the report was built)
  M11_TEST_OUTPUT_AUDIT_FULL.json    independent audit incl. the report (bootstrap re-derivation, tables)
  report/                            tools/m11_test_report.py output (tables, figures, bootstrap replicates)
  CHECKPOINTS_{BEFORE_FIRST,AFTER_LAST}_EVALUATION.json, R8_BACKUP_REVERIFICATION.json
Status M11_PREVIOUS_WORK_TEST_EVALUATION_COMPLETED_AND_AUDITED only if every gate passes.
"""
import csv
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "outputs/audit/M11_TEST"
ACTIVE = "configs/amendments/m11_previous_work_test_evaluation_authority.yaml"
ACTIVATION_COMMIT = "1af2c32368a8e2cec23bcf8bfe8bed104197525a"
TEST_ROOT = "/media/ext_data/student20261_gpat_m11_test_eval"
REPORT_DIR = "REPORT_1af2c32"


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def J(p):
    return json.loads(Path(p).read_text())


def main() -> int:
    auth = J(ROOT / ACTIVE)
    inv = J(ROOT / "configs/amendments/m11_previous_work_test_evaluation_inputs.yaml")
    rul = J(ROOT / "configs/amendments/m11_test_owner_rulings.yaml")
    listing = dict(reversed(l.split("  ", 1)) for l in (E / "TEST_OUTPUT_ROOT_SHA256.txt").read_text().splitlines() if l)
    ledger = [l.split("\t") for l in (E / "host_logs/m11_test_ledger.tsv").read_text().splitlines() if l]
    A1, A2 = J(E / "M11_TEST_OUTPUT_AUDIT_RUNS.json"), J(E / "M11_TEST_OUTPUT_AUDIT_FULL.json")
    RM = J(E / "report/REPORT_MANIFEST.json")
    cb, ca, r8 = J(E / "CHECKPOINTS_BEFORE_FIRST_EVALUATION.json"), J(E / "CHECKPOINTS_AFTER_LAST_EVALUATION.json"), \
        J(E / "R8_BACKUP_REVERIFICATION.json")
    order = [(d["group"], d["detector_seed"]) for d in auth["bindings"]["frozen_detectors"]]
    g = {}
    g["C01_authority_active_and_bound"] = auth["status"] == "OWNER_APPROVED_ACTIVE" and auth["approved"] is True \
        and {k for k, v in auth["authorizes"].items() if v} == {"test_evaluation", "test_manifest_read", "test_inference"} \
        and auth["bindings"]["evaluation_inputs"]["sha256"] == sha(ROOT / "configs/amendments/m11_previous_work_test_evaluation_inputs.yaml") \
        and auth["bindings"]["owner_rulings"]["sha256"] == sha(ROOT / "configs/amendments/m11_test_owner_rulings.yaml")
    g["C02_ledger_once_each_in_seed_major_order"] = [(r[2], int(r[3])) for r in ledger] == order \
        and all(r[4] == "0" for r in ledger) and (E / "host_logs/matrix.exit").read_text().strip() == "MATRIX_EXIT=0" \
        and not (E / "host_logs/STOPPED").exists()
    cmds = auth["execution_plan"]["per_detector"]
    g["C03_commands_verbatim_from_authority"] = all(
        (E / f"host_logs/{G}_s{S}.command").read_text().strip()
        == c.replace("<exec clone at the activation commit>", "/home/student20261/workdir/m11_test_exec")
        for (G, S), c in zip(order, cmds))
    runs, ok_runs = [], True
    inv_by = {(r["group"], r["detector_seed"]): r for r in inv["runs"]}
    for i, (G, S) in enumerate(order):
        d = E / f"runs/{G}_seed{S}"
        P, RS, FW = J(d / "provenance.json"), J(d / "run_status.json"), J(d / "firewall_report.json")
        rel = lambda n: f"./{G}/seed_{S}/{n}"                                     # noqa: E731
        ssha = sha(d / "scores.parquet")
        iv = inv_by[(G, S)]
        chk = {"copies_equal_test_root": all(listing.get(rel(n)) == sha(d / n) for n in
                                             ("provenance.json", "run_status.json", "firewall_report.json",
                                              "evaluation.json", "scores.parquet")),
               "scores_hash_ledger_provenance": ssha == ledger[i][5] == P["scores_sha256"],
               "frozen_identity": (P["group"], P["seed"], P["track_id"], P["checkpoint_file_sha256"],
                                   P["checkpoint_state_sha256"], P["frozen_val_threshold_hex"], P["selected_epoch"]) ==
                                  (G, S, iv["track_id"], iv["checkpoint_file_sha256"], iv["checkpoint_state_sha256"],
                                   iv["frozen_val_threshold_hex"], iv["selected_epoch"]),
               "mode_and_authority": P["mode"] == "SCIENTIFIC_TEST" and P["authority_sha256"] == sha(ROOT / ACTIVE),
               "exec_clone_clean_at_activation": P["git_head"] == ACTIVATION_COMMIT and P["git_status_porcelain"] == "",
               "evaluator_source_as_bound": P["evaluator_code_sha256"] == auth["bindings"]["evaluator_source"]["code_sha256"],
               "r1_precision": P["precision_policy"]["name"] == "CUDA_AMP_FP16_GRADSCALER_DETERMINISTIC",
               "gpu_and_env": P["gpu"]["gpus"][0]["uuid"] == auth["bindings"]["environment"]["gpu"]["uuid"]
               and all(P["environment"][k] == v for k, v in auth["bindings"]["environment"]["expected"].items()),
               "complete_and_firewall_clean": RS["status"] == "COMPLETE" and FW["violation_count"] == 0
               and FW["listing_attempts"] == 0 and RS["reader"]["atime_changed_files"] == 0,
               "audit_pass": A1["runs"][f"{G}|{S}"]["ok"] and A2["runs"][f"{G}|{S}"]["ok"]}
        ok_runs &= all(chk.values())
        runs.append({"group": G, "seed": S, "track_id": iv["track_id"], "run_id": iv["run_id"],
                     "checkpoint_file_sha256": iv["checkpoint_file_sha256"],
                     "frozen_val_threshold_hex": iv["frozen_val_threshold_hex"], "selected_epoch": iv["selected_epoch"],
                     "scores_path": f"{TEST_ROOT}/{G}/seed_{S}/scores.parquet", "scores_sha256": ssha,
                     "evaluation_sha256": sha(d / "evaluation.json"), "frames": RS["frames"], "videos": RS["videos"],
                     "inference_seconds": P["inference_seconds"], "start_utc": ledger[i][0], "end_utc": ledger[i][1],
                     "checks": chk})
    g["C04_all_24_runs_verified"] = ok_runs and len(runs) == 24
    g["C05_independent_audits_pass"] = A1["status"] == "PASS" and A1["runs_passed"] == 24 and A2["status"] == "PASS" \
        and A2["runs_passed"] == 24 and A2["report_audit"]["ok"] and all(A2["report_audit"]["gates"].values()) \
        and A1["exactly_24_detector_dirs"] and A2["exactly_24_detector_dirs"]
    rep_ok = all(listing.get(f"./{REPORT_DIR}/{k}") == v == sha(E / "report" / k) for k, v in RM["outputs_sha256"].items())
    g["C06_report_complete_and_identical"] = rep_ok and RM["split"] == "TEST" and RM["label"] == "SCIENTIFIC_TEST" \
        and len([k for k in RM["outputs_sha256"] if k.endswith(".csv")]) == 12 \
        and len([k for k in RM["outputs_sha256"] if k.startswith("figures/")]) == 10 \
        and RM["bootstrap_fail_closed_cells"] == [] and RM["evaluator_code_sha256"] == auth["bindings"]["evaluator_source"]["code_sha256"]
    evs = [J(E / f"runs/{G}_seed{S}/evaluation.json") for G, S in order]
    g["C07_no_fail_closed_metric"] = all(e["status"] == "COMPLETE" and e["fail_closed"] == [] for e in evs)
    g["C08_checkpoints_unchanged_before_and_after"] = cb["all_match"] and ca["all_match"] \
        and [x["host_sha256"] for x in cb["checkpoints"]] == [x["host_sha256"] for x in ca["checkpoints"]]
    g["C09_r8_backup_still_verified"] = r8["status"] == "R8_BACKUP_VERIFIED"
    g["C10_test_root_contains_only_expected"] = sorted({k.split("/")[1] for k in listing}) == sorted(
        {G for G, _ in order} | {REPORT_DIR}) and len([k for k in listing if k.endswith("scores.parquet")]) == 24
    ok = all(g.values())
    status = "M11_PREVIOUS_WORK_TEST_EVALUATION_COMPLETED_AND_AUDITED" if ok else "M11_TEST_FAILED_NEEDS_OWNER_REVIEW"
    t06 = list(csv.DictReader(io.StringIO((E / "report/T06_downstream_resnet18_video_primary.csv").read_text())))
    t06b = list(csv.DictReader(io.StringIO((E / "report/T06b_downstream_resnet18_video_E06b_native_secondary.csv").read_text())))
    rec = {"record": "M11_PREVIOUS_WORK_TEST_EVALUATION_CLOSURE", "schema": "m11_test_evaluation_closure_v1",
           "status": status, "gates": g, "activation_commit": ACTIVATION_COMMIT,
           "authority": {"path": ACTIVE, "sha256": sha(ROOT / ACTIVE)},
           "evaluation_inputs_sha256": auth["bindings"]["evaluation_inputs"]["sha256"],
           "owner_rulings_sha256": auth["bindings"]["owner_rulings"]["sha256"], "rulings": auth["owner_rulings"],
           "evaluator_source_sha256": auth["bindings"]["evaluator_source"]["code_sha256"],
           "test_split_identity": auth["bindings"]["dataset_split_authority"],
           "environment": auth["bindings"]["environment"], "test_output_root": TEST_ROOT,
           "execution": {"wrapper": "host_logs/m11_test_run.sh", "wrapper_sha256": sha(E / "host_logs/m11_test_run.sh"),
                         "exec_clone": "/home/student20261/workdir/m11_test_exec @ " + ACTIVATION_COMMIT,
                         "matrix_start": (E / "host_logs/matrix.start").read_text().strip(),
                         "matrix_end": (E / "host_logs/matrix.end").read_text().strip(),
                         "commands": {f"{G}|{S}": (E / f"host_logs/{G}_s{S}.command").read_text().strip() for G, S in order},
                         "post": auth["execution_plan"]["after_all_24"]},
           "runs": runs, "audits": {"runs_only": A1["status"], "full_with_report": A2["status"],
                                    "report_gates": A2["report_audit"]["gates"],
                                    "auditor_sha256": A2["auditor_sha256"]},
           "report": {"dir": f"{TEST_ROOT}/{REPORT_DIR}", "committed_copy": "outputs/audit/M11_TEST/report",
                      "outputs_sha256": RM["outputs_sha256"], "numpy_version": RM["numpy_version"]},
           "bootstrap": rul["R2_bootstrap_protocol"], "disclosures": inv["disclosures"],
           "disclosures_extra": ["SiW-Mv2 split is canonical-video/content-group disjoint, not subject disjoint (owner Q-14)",
                                 "SiW-Mv2 bootstrap unit content_group_id is a proxy for subject",
                                 "E06b B_NATIVE_FULL_SECONDARY reported only in T06b/T06d and the descriptive A01 appendix"],
           "declarations": ["exactly one TEST inference per frozen detector (24); no re-inference",
                            "no training, fine-tuning, threshold refitting, calibration or checkpoint/seed reselection",
                            "no TEST metric was displayed or inspected before both independent audits passed",
                            "no DINOv3, no GPAT"],
           "backup": {"checkpoints": "R8: /home/cong/GPAT_TransferBench_checkpoint_backup/m10_selected_checkpoints "
                                     "(laptop NVMe) re-verified " + r8["status"],
                      "test_outputs": "single copy under the TEST output root on HDD UUID 608647d2; committed evidence "
                                      "copies (scores, evaluations, report) are not a backup of the raw output root"},
           "reproduction": ["clone the repository at " + ACTIVATION_COMMIT + " (clean)",
                            "re-audit from the saved scores: tools/m11_test_output_auditor.py --split TEST "
                            "[--report-dir <report>] (needs the ACTIVE authority; reads the TEST output root only)",
                            "rebuild the report from the saved scores (never re-infer): tools/m11_test_report.py "
                            "--split TEST --out <new dir>",
                            "python3 tools/m11_test_closure.py re-derives this record"],
           "headline_primary_table": [{k: r[k] for k in ("method_id", "track_id", "ACER_display", "AUC_display",
                                                          "EER_display")} for r in t06 + t06b]}
    (E / "M11_TEST_EVALUATION_CLOSURE.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    md = ["# M11 previous-work TEST evaluation closure", "", f"Status: **{status}**", "",
          f"Activation commit `{ACTIVATION_COMMIT}`; authority sha256 `{rec['authority']['sha256']}`.", "",
          "| Gate | Result |", "|---|---|"] + [f"| `{k}` | {'PASS' if v else 'FAIL'} |" for k, v in g.items()]
    md += ["", "## Runs", "", "| Seed | Group | Track | Checkpoint SHA256 | Threshold (hex) | Scores SHA256 | Frames | Videos |",
           "|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['seed']} | {r['group']} | {r['track_id']} | `{r['checkpoint_file_sha256']}` | "
           f"`{r['frozen_val_threshold_hex']}` | `{r['scores_sha256']}` | {r['frames']} | {r['videos']} |" for r in runs]
    md += ["", "## Primary video-level results (mean ± sample SD over seeds 42/1337/2026; RAW-MATCHED)", "",
           "| Method | Track | ACER | AUC | EER |", "|---|---|---|---|---|"]
    md += [f"| {r['method_id']} | {r['track_id']} | {r['ACER_display']} | {r['AUC_display']} | {r['EER_display']} |"
           for r in t06 + t06b]
    md += ["", "E06b is a separate native secondary track and is not ranked with track A. Per-seed 95% cluster-bootstrap "
               "CIs: report/T06e_bootstrap_ci_per_seed.csv. No significance claims (R6).", ""]
    (E / "M11_TEST_EVALUATION_CLOSURE.md").write_text("\n".join(md))
    (E / "M11_TEST_EVALUATION_CLOSURE_SHA256.txt").write_text("".join(
        f"{sha(E / n)}  outputs/audit/M11_TEST/{n}\n" for n in ("M11_TEST_EVALUATION_CLOSURE.json",
                                                              "M11_TEST_EVALUATION_CLOSURE.md")))
    print(json.dumps({"status": status, "failed": [k for k, v in g.items() if not v]}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
