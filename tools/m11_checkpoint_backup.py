"""M11 checkpoint backup procedure for the 24 frozen M10 detector checkpoints (single copy on the GPU-host HDD).

    python3 tools/m11_checkpoint_backup.py plan --host HOST [--out PLAN.json]
        read-only: re-hashes and stats the 24 source checkpoints on the host (sha256sum + stat over ssh) and
        compares them with the frozen inventory; prints the total size and the copy commands. Copies nothing.

    python3 tools/m11_checkpoint_backup.py copy --host HOST --dest DIR --owner-ruling R8
        copies each checkpoint with scp (source read-only) into DIR/<group>/seed_<seed>/<file>; DIR must be empty,
        must be on a different physical device than the source HDD (UUID 608647d2-...), and the owner ruling id
        must be given. After the copy every destination file is re-hashed and must equal the frozen SHA256; the
        source files are re-hashed and must be unchanged. Writes DIR/BACKUP_MANIFEST.json and chmods copies 0444.
        Never deletes, moves or replaces a source file. Not executed in M11 preparation (no authorized destination).
"""
import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUTS = "configs/amendments/m11_previous_work_test_evaluation_inputs.yaml"
SOURCE_UUID = "608647d2-9cb0-45b0-b999-73c080ba909b"


def inventory():
    return json.loads((ROOT / INPUTS).read_text())["runs"]


def host_facts(host, paths):
    cmd = "set -e; for f in " + " ".join(shlex.quote(p) for p in paths) + \
          "; do sha256sum \"$f\"; stat -c '%n|%s|%a|%U|%Y|%F' \"$f\"; done; " \
          "findmnt -no UUID,SOURCE --target /media/ext_data/student20261_gpat_m10_detectors"
    out = subprocess.run(["ssh", host, cmd], check=True, capture_output=True, text=True).stdout.splitlines()
    shas, stats = {}, {}
    for line in out[:-1]:
        if "|" in line:
            n, size, mode, owner, mtime, ftype = line.split("|")
            stats[n] = {"size": int(size), "mode": mode, "owner": owner, "mtime": int(mtime), "type": ftype}
        else:
            h, n = line.split("  ", 1)
            shas[n] = h
    return shas, stats, out[-1]


def plan(a):
    runs = inventory()
    paths = [r["checkpoint_path"] for r in runs]
    shas, stats, mount = host_facts(a.host, paths)
    rows = [{"group": r["group"], "seed": r["detector_seed"], "path": r["checkpoint_path"],
             "frozen_sha256": r["checkpoint_file_sha256"], "host_sha256": shas.get(r["checkpoint_path"]),
             "match": shas.get(r["checkpoint_path"]) == r["checkpoint_file_sha256"], **stats.get(r["checkpoint_path"], {})}
            for r in runs]
    rec = {"record": "M11_CHECKPOINT_BACKUP_PLAN", "host_mount": mount, "source_uuid_expected": SOURCE_UUID,
           "checkpoints": rows, "all_match": all(x["match"] for x in rows) and len(rows) == 24,
           "total_bytes": sum(x.get("size", 0) for x in rows),
           "independent_backup_exists": False,
           "procedure": ["owner designates a destination on a physically independent device (ruling R8)",
                         "python3 tools/m11_checkpoint_backup.py copy --host HOST --dest DIR --owner-ruling R8",
                         "the tool verifies every copy's SHA256 against the frozen inventory and re-hashes the sources",
                         "commit DIR/BACKUP_MANIFEST.json (hashes only, no checkpoint bytes) as evidence"]}
    text = json.dumps(rec, indent=1, sort_keys=True) + "\n"
    if a.out:
        Path(a.out).write_text(text)
    print(json.dumps({"all_match": rec["all_match"], "total_bytes": rec["total_bytes"], "mount": mount}))
    return 0 if rec["all_match"] and SOURCE_UUID in mount else 1


def copy(a):
    if a.owner_ruling != "R8":
        print("refused: the owner ruling R8 (backup destination) is required", file=sys.stderr)
        return 3
    dest = Path(a.dest).resolve()
    if not dest.is_dir() or any(dest.iterdir()):
        print("refused: destination must be an existing empty directory", file=sys.stderr)
        return 3
    dsrc = subprocess.run(["findmnt", "-no", "UUID", "--target", str(dest)], capture_output=True, text=True).stdout.strip()
    if dsrc == SOURCE_UUID:
        print("refused: destination is on the source HDD", file=sys.stderr)
        return 3
    runs = inventory()
    before, _, _ = host_facts(a.host, [r["checkpoint_path"] for r in runs])
    if any(before.get(r["checkpoint_path"]) != r["checkpoint_file_sha256"] for r in runs):
        print("refused: a source checkpoint differs from the frozen SHA256", file=sys.stderr)
        return 1
    rows = []
    for r in runs:
        d = dest / r["group"] / f"seed_{r['detector_seed']}"
        d.mkdir(parents=True, exist_ok=False)
        target = d / Path(r["checkpoint_path"]).name
        subprocess.run(["scp", "-q", "-p", f"{a.host}:{r['checkpoint_path']}", str(target)], check=True)
        h = hashlib.sha256(target.read_bytes()).hexdigest()
        os.chmod(target, 0o444)
        rows.append({"group": r["group"], "seed": r["detector_seed"], "source": r["checkpoint_path"],
                     "copy": str(target), "sha256": h, "verified": h == r["checkpoint_file_sha256"]})
    after, _, _ = host_facts(a.host, [r["checkpoint_path"] for r in runs])
    rec = {"record": "M11_CHECKPOINT_BACKUP", "dest": str(dest), "dest_uuid": dsrc, "rows": rows,
           "all_verified": all(x["verified"] for x in rows), "sources_unchanged": after == before}
    (dest / "BACKUP_MANIFEST.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"all_verified": rec["all_verified"], "sources_unchanged": rec["sources_unchanged"]}))
    return 0 if rec["all_verified"] and rec["sources_unchanged"] else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--host", required=True)
    p.add_argument("--out")
    c = sub.add_parser("copy")
    c.add_argument("--host", required=True)
    c.add_argument("--dest", required=True)
    c.add_argument("--owner-ruling", required=True)
    a = ap.parse_args(argv)
    return plan(a) if a.cmd == "plan" else copy(a)


if __name__ == "__main__":
    raise SystemExit(main())
