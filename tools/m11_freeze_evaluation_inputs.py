"""M11: freeze the previous-work TEST evaluation inputs (stdlib only; reads committed records only, never TEST).

    python3 tools/m11_freeze_evaluation_inputs.py [--check]

Builds configs/amendments/m11_previous_work_test_evaluation_inputs.yaml (JSON content, as every amendment record in
this repo) from the independently verified M10 closure (outputs/audit/M11_PREP/M10_CLOSURE_VERIFICATION.json, status
M10_CLOSURE_INDEPENDENTLY_VERIFIED required) and the approved authorities it names. Every bound file is re-hashed and
must equal the value recorded by the authority that bound it; any mismatch refuses the freeze.

The output is deterministic (no clock, no host state), so --check re-derives it and fails if the committed file
differs by a single byte. After this freeze no checkpoint, threshold, seed, method or track label may change: the TEST
launch authority binds this file by SHA256.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = "configs/amendments/m11_previous_work_test_evaluation_inputs.yaml"
VERIFY = "outputs/audit/M11_PREP/M10_CLOSURE_VERIFICATION.json"
AUTH = "configs/amendments/m10_resnet18_science_launch_authority.yaml"
DEC = "configs/amendments/m10_resnet18_owner_decisions.yaml"
CONTRACT = "configs/amendments/m8_downstream_evaluator_contract.yaml"
CLOSURE = "outputs/audit/M10_TRAIN_VAL_MATRIX_CLOSURE.json"
CLOSURE_COMMIT = "aba69097b2dd8291263c48a1317767332c696fa6"
SPLIT_COUNTS = "outputs/audit/M3_SPLIT_COUNTS.csv"
SPLIT_COUNTS_SHA256 = "265e8a77446ae68bb518ae2eeea1b623af6d61567dc78507225eea2d152f4629"
ATTACK_MAP = "configs/frozen/attack_map_v1.yaml"
METHOD_STATUS = "outputs/audit/method_status.csv"
METHOD_NAMES = {"E00": "Real only (no synthetic)", "E01": "FAS-Aug", "E02": "Frequency Substitution", "E03": "STDN",
                "E04": "Physics-STD", "E05": "PCGAN", "E06b": "DSDG-NATIVE", "E06c": "DSDG-BIN-IDFREE"}


class FreezeError(RuntimeError):
    pass


def sha(p) -> str:
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def need(cond, msg):
    if not cond:
        raise FreezeError(msg)


def build() -> dict:
    V = json.loads((ROOT / VERIFY).read_text())
    need(V["status"] == "M10_CLOSURE_INDEPENDENTLY_VERIFIED" and V["runs_verified"] == 24
         and all(V["global_gates"].values()), "M10 closure is not independently verified")
    A = json.loads((ROOT / AUTH).read_text())
    D = json.loads((ROOT / DEC).read_text())
    K = json.loads((ROOT / CONTRACT).read_text())
    CL = json.loads((ROOT / CLOSURE).read_text())
    need(K["status"] == "OWNER_APPROVED" and K["approved"] is True, "evaluator contract not approved")
    need(D["status"] == "OWNER_APPROVED" and D["approved"] is True, "owner decisions not approved")
    b = A["bindings"]
    for key in ("frozen_config", "evaluator_contract", "owner_decisions", "precision_pin"):
        need(sha(b[key]["path"]) == b[key]["sha256"], f"{b[key]['path']} differs from the launch authority binding")
    need(sha(b["environment"]["lock_path"]) == b["environment"]["lock_sha256"], "environment lock differs")
    for p, h in b["source"]["code_sha256"].items():
        need(sha(p) == h, f"detector source {p} differs from the launch authority binding")
    clo_lines = dict(reversed(l.split("  ", 1)) for l in
                     (ROOT / "outputs/audit/M10_TRAIN_VAL_MATRIX_CLOSURE_SHA256.txt").read_text().splitlines() if l)
    need(clo_lines.get(CLOSURE) == sha(CLOSURE), "M10 closure record differs from its committed SHA256")
    families = {}
    for g, f in A["bank_families"].items():
        need(sha(f["closure"]) == f["closure_sha256"], f"{g} bank family closure differs")
        families[g] = {"closure": f["closure"], "closure_sha256": f["closure_sha256"],
                       "bank_manifest_sha256_by_seed": f["banks"]}
    need(sorted(families) == ["E01", "E02", "E03", "E04", "E05", "E06b", "E06c"], "seven bank families expected")
    need(sha(METHOD_STATUS) == D["O7_track_labels"]["source"].split("sha256 ")[1].split(")")[0],
         "method_status.csv differs from the O7 binding")
    need(sha(SPLIT_COUNTS) == SPLIT_COUNTS_SHA256, "M3 split counts differ")
    tracks = D["O7_track_labels"]["mapping"]
    need(tracks == A["matrix"]["tracks"], "track labels differ between O7 and the launch authority")
    runs = []
    for i in V["inventory"]:
        cr = next(r for r in CL["runs"] if r["group"] == i["group"] and r["seed"] == i["seed"])
        need(cr["checkpoint_file_sha256"] == i["checkpoint_file_sha256"]
             and cr["frozen_val_threshold_hex"] == i["frozen_val_threshold_hex"]
             and cr["selected_epoch"] == i["selected_epoch"], f"closure/verification mismatch {i['group']} {i['seed']}")
        need(i["track_id"] == tracks[i["group"]], "track label mismatch")
        runs.append({
            "group": i["group"], "method_name": METHOD_NAMES[i["group"]], "track_id": i["track_id"],
            "detector_seed": i["seed"], "bank_seed": None if i["group"] == "E00" else i["seed"],
            "bank_manifest_sha256": i["bank_manifest_sha256"], "run_id": i["run_id"],
            "execution_commit": i["execution_commit"], "selected_epoch": i["selected_epoch"],
            "frozen_val_threshold_hex": i["frozen_val_threshold_hex"],
            "frozen_val_threshold": float.fromhex(i["frozen_val_threshold_hex"]),
            "val_video_acer": i["val_acer"], "val_video_auc": i["val_auc"],
            "checkpoint_path": i["checkpoint_path"], "checkpoint_file_sha256": i["checkpoint_file_sha256"],
            "checkpoint_state_sha256": i["checkpoint_state_sha256"], "checkpoint_size_bytes": i["checkpoint_size_bytes"],
            "selected_val_predictions_sha256": i["selected_predictions_sha256"],
            "audit_record": f"outputs/audit/M10_RUNS/M10_{i['group']}_SEED{i['seed']}_AUDIT.json",
            "audit_record_sha256": i["audit_record_sha256"]})
    need(len(runs) == 24 and len({(r["group"], r["detector_seed"]) for r in runs}) == 24, "24 distinct runs expected")
    need(len({r["checkpoint_file_sha256"] for r in runs}) == 24, "checkpoint hashes must be distinct")
    return {
        "schema_version": "m11_previous_work_test_evaluation_inputs_v1",
        "record": "M11_PREVIOUS_WORK_TEST_EVALUATION_INPUTS",
        "status": "FROZEN_EVALUATION_INPUT_INVENTORY",
        "scope": "ResNet-18 downstream evaluator; E00 and the seven previous-work baselines E01-E06c (E06a superseded "
                 "by A1, E07 excluded by A9); seeds 42, 1337, 2026; previous-work TEST evaluation only (no DINOv3, "
                 "no GPAT)",
        "immutability": "No checkpoint, threshold, seed, method or track label may change after this freeze. A TEST "
                        "evaluation that does not match this file byte for byte (by its SHA256 bound in the TEST "
                        "authority) is refused. Re-selection of any checkpoint, threshold or seed on TEST is forbidden.",
        "test_accessed_when_frozen": False,
        "m10_closure": {"commit": CLOSURE_COMMIT, "record": CLOSURE, "record_sha256": sha(CLOSURE),
                        "record_md_sha256": sha("outputs/audit/M10_TRAIN_VAL_MATRIX_CLOSURE.md"),
                        "status": CL["status"], "independent_verification": VERIFY,
                        "independent_verification_sha256": sha(VERIFY),
                        "independent_verification_status": V["status"]},
        "detector_source": {"commit": b["source"]["commit"], "code_sha256": b["source"]["code_sha256"],
                            "execution_commits": "per run (each an ancestor of the closure commit; verified)"},
        "frozen_configuration": {
            "downstream_resnet18": b["frozen_config"], "evaluator_contract": b["evaluator_contract"],
            "owner_decisions": b["owner_decisions"], "precision_pin": b["precision_pin"],
            "launch_authority": {"path": AUTH, "sha256": sha(AUTH)},
            "approved_owner_decisions": D["decisions"], "evaluator_contract_decisions": K["decisions"]},
        "environment": {"name": b["environment"]["name"], "lock_path": b["environment"]["lock_path"],
                        "lock_sha256": b["environment"]["lock_sha256"], "expected": b["environment"]["expected"],
                        "imagenet_weights": b["imagenet_weights"], "gpu": b["gpu"]},
        "bank_families": families,
        "method_and_track_labels": {
            "source": METHOD_STATUS, "source_sha256": sha(METHOD_STATUS), "mapping": tracks,
            "method_names": METHOD_NAMES,
            "primary_identity_free_comparison": sorted(g for g, t in tracks.items()
                                                       if t == "A_FAIR_COMMON_IDENTITY_FREE"),
            "lower_bound_reference": ["E00"],
            "separate_secondary_track": {"E06b": "B_NATIVE_FULL_SECONDARY: reported in its own table, never pooled "
                                                 "or ranked with the A_FAIR_COMMON_IDENTITY_FREE methods"}},
        "dataset_split_authority": {
            "split_v1_sha256": A["data"]["split_v1"], "m2_accounting_sha256": A["data"]["m2_accounting"],
            "m3_split_counts": {"path": SPLIT_COUNTS, "sha256": SPLIT_COUNTS_SHA256,
                                "use": "expected per-dataset TEST population (videos, frames, live/spoof videos) checked "
                                       "at evaluation time; the TEST rows of this file were not read during "
                                       "preparation"},
            "attack_map": {"path": ATTACK_MAP, "sha256": sha(ATTACK_MAP)},
            "test_firewall": "TEST sealed: no TEST manifest row, frame, label, count or prediction was read while "
                             "preparing M11; TEST is read only by the M11 evaluator under an OWNER_APPROVED_ACTIVE TEST "
                             "authority that binds this file"},
        "reporting_view": {"primary": "RAW-MATCHED (O6 A_RAW_MATCHED_PRIMARY), declared before TEST",
                           "quality_matched": D["O6_reporting_view"]["secondary"] + "; " + D["O6_reporting_view"]["n_common"]
                           + "; the 24 detectors were trained on the RAW-MATCHED pools, so no QUALITY-MATCHED TEST "
                             "number exists in this stage"},
        "disclosures": CL["disclosures"],
        "runs": runs,
    }


def render(rec: dict) -> str:
    return json.dumps(rec, indent=1, sort_keys=True) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="re-derive and compare with the committed file")
    a = ap.parse_args(argv)
    text = render(build())
    p = ROOT / OUT
    if a.check:
        ok = p.is_file() and p.read_text() == text
        print(json.dumps({"check": "IDENTICAL" if ok else "DIFFERS", "sha256": hashlib.sha256(text.encode()).hexdigest()}))
        return 0 if ok else 1
    if p.exists() and p.read_text() != text:
        print("refusing to overwrite a different frozen inventory", file=sys.stderr)
        return 2
    p.write_text(text)
    print(json.dumps({"written": OUT, "sha256": hashlib.sha256(text.encode()).hexdigest()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
