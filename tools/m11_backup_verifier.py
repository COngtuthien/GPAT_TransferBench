"""M11 independent verification of the R8 checkpoint backup (shares no code with tools/m11_checkpoint_backup.py).

    python3 tools/m11_backup_verifier.py --dest DIR --out outputs/audit/M11_PRETEST/R8_BACKUP_VERIFICATION.json

Re-hashes every file under DIR with the system `sha256sum` and compares against the frozen evaluation-input inventory
(not against the manifest's own claims): exactly the 24 expected files at <group>/seed_<seed>/detector/<name> plus
BACKUP_MANIFEST.json and nothing else; sizes equal the frozen sizes; copies read-only (0400) in 0700 directories owned
by the user; no symlinks; the manifest's rows, hashes, device identities and verdicts agree with what is on disk.
Status R8_BACKUP_VERIFIED only if every check passes.
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUTS = "configs/amendments/m11_previous_work_test_evaluation_inputs.yaml"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dest = Path(a.dest)
    inv = json.loads((ROOT / INPUTS).read_text())["runs"]
    expect = {f"{r['group']}/seed_{r['detector_seed']}/detector/{Path(r['checkpoint_path']).name}": r for r in inv}
    files = sorted(str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file() or p.is_symlink())
    dirs = [dest] + sorted(p for p in dest.rglob("*") if p.is_dir())
    out = subprocess.run(["sha256sum", "--", *expect.keys()], cwd=dest, capture_output=True, text=True)
    got = dict(reversed(l.split("  ", 1)) for l in out.stdout.splitlines() if l)
    M = json.loads((dest / "BACKUP_MANIFEST.json").read_text())
    fm = subprocess.run(["findmnt", "-no", "UUID", "--target", str(dest)], capture_output=True, text=True).stdout.strip()
    c = {}
    c["V01_exact_file_set"] = files == sorted(list(expect) + ["BACKUP_MANIFEST.json"])
    c["V02_sha256sum_exit_0"] = out.returncode == 0
    c["V03_hashes_equal_frozen_inventory"] = len(got) == 24 and all(
        got.get(k) == r["checkpoint_file_sha256"] for k, r in expect.items())
    c["V04_sizes_equal_frozen"] = all((dest / k).stat().st_size == r["checkpoint_size_bytes"] for k, r in expect.items())
    c["V05_permissions_private_readonly"] = all(((dest / k).stat().st_mode & 0o777) == 0o400 for k in expect) \
        and all((d.stat().st_mode & 0o777) == 0o700 for d in dirs) \
        and all(p.stat().st_uid == os.getuid() for p in [*dirs, *(dest / k for k in expect)])
    c["V06_no_symlinks"] = not any(p.is_symlink() for p in dest.rglob("*")) and not dest.is_symlink()
    rows = {f"{x['group']}/seed_{x['seed']}/detector/{Path(x['dest_path']).name}": x for x in M["rows"]}
    c["V07_manifest_rows_agree_with_disk"] = set(rows) == set(expect) and all(
        rows[k]["dest_sha256"] == got.get(k) == rows[k]["source_sha256"] == rows[k]["frozen_sha256"]
        and rows[k]["dest_path"] == str(dest / k) and rows[k]["source_path"] == expect[k]["checkpoint_path"]
        and rows[k]["verified"] is True for k in expect)
    c["V08_manifest_verdicts"] = M["all_verified"] is True and M["sources_unchanged"] is True and M["files"] == 24 \
        and all(x["exit_code"] == 0 for x in M["commands"]) and len(M["commands"]) == 24 \
        and all(M["pre_copy"]["gates"].values())
    c["V09_physically_independent"] = fm == M["pre_copy"]["dest_device"]["uuid"] \
        and M["pre_copy"]["source_device"]["uuid"] == "608647d2-9cb0-45b0-b999-73c080ba909b" \
        and M["pre_copy"]["dest_device"]["uuid"] != M["pre_copy"]["source_device"]["uuid"] \
        and M["pre_copy"]["dest_device"]["host"] != M["pre_copy"]["source_device"]["host"]
    c["V10_inventory_binding"] = M["inventory_sha256"] == \
        subprocess.run(["sha256sum", str(ROOT / INPUTS)], capture_output=True, text=True).stdout.split()[0]
    ok = all(c.values())
    rec = {"record": "M11_R8_BACKUP_VERIFICATION", "status": "R8_BACKUP_VERIFIED" if ok else "R8_BACKUP_NOT_VERIFIED",
           "dest": str(dest), "dest_uuid": fm, "checks": c, "files_hashed": len(got),
           "total_bytes": sum((dest / k).stat().st_size for k in expect),
           "manifest_sha256": subprocess.run(["sha256sum", str(dest / "BACKUP_MANIFEST.json")], capture_output=True,
                                             text=True).stdout.split()[0],
           "sha256sum_output": out.stdout, "independence": "system sha256sum + frozen inventory; no code shared with "
                                                          "tools/m11_checkpoint_backup.py"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"status": rec["status"], "failed": [k for k, v in c.items() if not v]}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
