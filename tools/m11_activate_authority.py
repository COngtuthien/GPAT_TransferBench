"""M11 R9: derive the ACTIVE TEST authority from the qualified FINAL_DRAFT, changing only the permitted fields.

    python3 tools/m11_activate_authority.py [--check]

Permitted changes (owner R9 decision R9_OWNER_APPROVED_TEST_ACTIVATION, 2026-12-02):
  status                         FINAL_DRAFT_NOT_ACTIVE -> OWNER_APPROVED_ACTIVE
  approved                       false -> true
  authorizes.test_evaluation / test_manifest_read / test_inference   false -> true
  owner_rulings.R9               PENDING_OWNER_ACTIVATION -> R9_OWNER_APPROVED_TEST_ACTIVATION
  r9_activation                  added: decision, date, FINAL_DRAFT path + SHA256
Every other field, including every binding and every other authorizes flag (all false), is byte-identical to the
FINAL_DRAFT. --check re-derives the ACTIVE file and verifies the permitted-change invariant.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL = "configs/amendments/m11_previous_work_test_evaluation_authority.FINAL_DRAFT.yaml"
ACTIVE = "configs/amendments/m11_previous_work_test_evaluation_authority.yaml"
FINAL_SHA256 = "bfed2e4a48b28d97bbe47d45f0ab324f6dddb76ce558370c3ac8b8d680de20a9"
TEST_FLAGS = ("test_evaluation", "test_manifest_read", "test_inference")


def derive() -> dict:
    raw = (ROOT / FINAL).read_bytes()
    if hashlib.sha256(raw).hexdigest() != FINAL_SHA256:
        raise SystemExit("FINAL_DRAFT differs from the qualified FINAL_DRAFT")
    d = json.loads(raw)
    if d["status"] != "FINAL_DRAFT_NOT_ACTIVE" or d["approved"] is not False or any(d["authorizes"].values()):
        raise SystemExit("FINAL_DRAFT is not in its inactive state")
    d["status"] = "OWNER_APPROVED_ACTIVE"
    d["approved"] = True
    for k in TEST_FLAGS:
        d["authorizes"][k] = True
    d["owner_rulings"]["R9"] = "R9_OWNER_APPROVED_TEST_ACTIVATION"
    d["r9_activation"] = {
        "decision": "R9_OWNER_APPROVED_TEST_ACTIVATION", "date": "2026-12-02",
        "owner_ruling": "The owner approves activation of the qualified M11 previous-work TEST evaluation authority: "
                        "exactly one TEST inference per frozen detector (24), in seed-major order, under every binding "
                        "of the FINAL_DRAFT; no training, threshold refit, checkpoint/seed reselection, DINOv3 or GPAT.",
        "final_draft": {"path": FINAL, "sha256": FINAL_SHA256},
        "changed_fields": ["status", "approved", *[f"authorizes.{k}" for k in TEST_FLAGS], "owner_rulings.R9",
                           "r9_activation"]}
    return d


def invariant(active: dict, final: dict) -> bool:
    a = json.loads(json.dumps(active))
    a["status"], a["approved"] = final["status"], final["approved"]
    for k in TEST_FLAGS:
        a["authorizes"][k] = final["authorizes"][k]
    a["owner_rulings"]["R9"] = final["owner_rulings"]["R9"]
    a.pop("r9_activation", None)
    others_false = all(v is False for k, v in active["authorizes"].items() if k not in TEST_FLAGS)
    return a == final and others_false and all(active["authorizes"][k] is True for k in TEST_FLAGS)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    d = derive()
    text = json.dumps(d, indent=1, sort_keys=True) + "\n"
    p = ROOT / ACTIVE
    final = json.loads((ROOT / FINAL).read_text())
    if a.check:
        ok = p.is_file() and p.read_text() == text and invariant(json.loads(p.read_text()), final)
        print(json.dumps({"check": "IDENTICAL_AND_INVARIANT" if ok else "DIFFERS",
                          "sha256": hashlib.sha256(text.encode()).hexdigest()}))
        return 0 if ok else 1
    if p.exists():
        print("refusing: the ACTIVE authority already exists", file=sys.stderr)
        return 2
    assert invariant(d, final)
    p.write_text(text)
    print(json.dumps({"written": ACTIVE, "sha256": hashlib.sha256(text.encode()).hexdigest()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
