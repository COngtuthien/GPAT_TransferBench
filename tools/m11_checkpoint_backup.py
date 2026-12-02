"""M11 checkpoint backup procedure for the 24 frozen M10 detector checkpoints (single copy on the GPU-host HDD).

    python3 tools/m11_checkpoint_backup.py plan --host HOST [--out PLAN.json]
        read-only: re-hashes and stats the 24 source checkpoints on the host (sha256sum + stat over ssh) and
        compares them with the frozen inventory; prints the total size and the copy commands. Copies nothing.

    python3 tools/m11_checkpoint_backup.py copy --host HOST --dest DIR --owner-ruling R8
        gates G01-G08 first (absolute path, no symlink/traversal, not a project root, no overwrite, capacity with a
        5 GiB reserve, physically distinct device/host/filesystem, user-owned, 24 sources equal to the frozen SHA256
        and size); then scp (source read-only) to DIR/<group>/seed_<seed>/detector/<file>.partial, hash, chmod 0400,
        hard-link to the final name (never overwrites), record every command and exit code; afterwards re-hashes the
        sources (must be unchanged) and writes DIR/BACKUP_MANIFEST.json (0400). Directories are 0700.

    python3 tools/m11_checkpoint_backup.py check --host HOST --dest DIR     gates only, no copy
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


FORBIDDEN_ROOTS = ("/home/cong/GPAT_TransferBench", "/media/cong/Data", "/home/cong/.venvs", "/home/cong/.claude")
RESERVE_BYTES = 5 * 1024 ** 3


def _run(cmd, log):
    p = subprocess.run(cmd, capture_output=True, text=True)
    log.append({"command": " ".join(shlex.quote(c) for c in cmd), "exit_code": p.returncode,
                "stderr": p.stderr.strip()[-500:]})
    return p


def dest_device(dest: Path) -> dict:
    fm = subprocess.run(["findmnt", "-no", "SOURCE,UUID,FSTYPE,TARGET", "--target", str(dest)], capture_output=True,
                        text=True).stdout.split()
    src = fm[0]
    pk = subprocess.run(["lsblk", "-no", "PKNAME", src], capture_output=True, text=True).stdout.strip()
    model = subprocess.run(["lsblk", "-dno", "MODEL,SERIAL,TRAN", f"/dev/{pk}"], capture_output=True,
                           text=True).stdout.strip()
    return {"source": src, "uuid": fm[1], "fstype": fm[2], "mount": fm[3], "disk": pk, "model_serial_tran": model,
            "host": os.uname().nodename}


def source_device(host) -> dict:
    out = subprocess.run(["ssh", host, "findmnt -no SOURCE,UUID,FSTYPE --target "
                          "/media/ext_data/student20261_gpat_m10_detectors; lsblk -dno MODEL,SERIAL,TRAN /dev/sda; "
                          "hostname"], check=True, capture_output=True, text=True).stdout.splitlines()
    src, uuid, fstype = out[0].split()
    return {"source": src, "uuid": uuid, "fstype": fstype, "model_serial_tran": out[1].strip(), "host": out[2].strip()}


def gates_before(dest: Path, total: int, host: str) -> dict:
    g = {}
    g["G01_absolute_no_traversal"] = dest.is_absolute() and ".." not in dest.parts
    anc = [p for p in [dest, *dest.parents] if p.exists()]
    g["G02_no_symlink_in_path"] = not any(p.is_symlink() for p in [dest, *dest.parents]) \
        and os.path.realpath(dest) == str(dest)
    g["G03_not_a_project_root"] = not any(str(dest) == r or str(dest).startswith(r + "/") for r in FORBIDDEN_ROOTS)
    g["G04_no_overwrite_dest_absent_or_empty"] = not dest.exists() or (dest.is_dir() and not any(dest.iterdir()))
    st = os.statvfs(anc[0])
    g["G05_capacity"] = st.f_bavail * st.f_frsize > total + RESERVE_BYTES
    dd, sd = dest_device(anc[0]), source_device(host)
    g["G06_physically_distinct_device"] = dd["uuid"] != sd["uuid"] and dd["uuid"] != SOURCE_UUID \
        and sd["uuid"] == SOURCE_UUID and dd["host"] != sd["host"] and dd["model_serial_tran"] != sd["model_serial_tran"]
    g["G07_owned_by_user"] = os.stat(anc[0]).st_uid == os.getuid()
    return {"gates": g, "dest_device": dd, "source_device": sd, "free_bytes": st.f_bavail * st.f_frsize,
            "needed_bytes": total, "reserve_bytes": RESERVE_BYTES}


def copy(a):
    if a.owner_ruling != "R8":
        print("refused: the owner ruling R8 (backup destination) is required", file=sys.stderr)
        return 3
    dest = Path(a.dest)
    runs = inventory()
    total = sum(r["checkpoint_size_bytes"] for r in runs)
    pre = gates_before(dest, total, a.host)
    log = []
    before, st_before, mount = host_facts(a.host, [r["checkpoint_path"] for r in runs])
    pre["gates"]["G08_sources_match_frozen_24"] = len(runs) == 24 and all(
        before.get(r["checkpoint_path"]) == r["checkpoint_file_sha256"]
        and st_before[r["checkpoint_path"]]["size"] == r["checkpoint_size_bytes"]
        and st_before[r["checkpoint_path"]]["type"] == "regular file" for r in runs) and SOURCE_UUID in mount
    if not all(pre["gates"].values()):
        print(json.dumps({"status": "REFUSED", "failed": [k for k, v in pre["gates"].items() if not v]}))
        return 3
    old = os.umask(0o077)
    try:
        dest.mkdir(parents=True, exist_ok=True)
        os.chmod(dest, 0o700)
        rows = []
        for r in runs:
            d = dest / r["group"] / f"seed_{r['detector_seed']}" / "detector"
            d.mkdir(parents=True, exist_ok=False)
            target = d / Path(r["checkpoint_path"]).name
            tmp = d / (target.name + ".partial")
            p = _run(["scp", "-q", "-p", f"{a.host}:{r['checkpoint_path']}", str(tmp)], log)
            if p.returncode != 0:
                raise SystemExit(f"scp failed for {r['checkpoint_path']}")
            h = hashlib.sha256(tmp.read_bytes()).hexdigest()
            if h != r["checkpoint_file_sha256"]:
                raise SystemExit(f"copy hash mismatch {target}")
            os.chmod(tmp, 0o400)
            os.link(tmp, target)                          # no overwrite: link fails if target exists
            os.unlink(tmp)
            rows.append({"group": r["group"], "seed": r["detector_seed"], "track_id": r["track_id"],
                         "selected_epoch": r["selected_epoch"], "source_path": r["checkpoint_path"],
                         "source_sha256": before[r["checkpoint_path"]], "frozen_sha256": r["checkpoint_file_sha256"],
                         "source_size": st_before[r["checkpoint_path"]]["size"],
                         "dest_path": str(target), "dest_sha256": h, "dest_size": target.stat().st_size,
                         "dest_mode": oct(target.stat().st_mode & 0o777),
                         "verified": h == r["checkpoint_file_sha256"] == before[r["checkpoint_path"]]
                         and target.stat().st_size == r["checkpoint_size_bytes"]})
    finally:
        os.umask(old)
    after, st_after, _ = host_facts(a.host, [r["checkpoint_path"] for r in runs])
    rec = {"record": "M11_CHECKPOINT_BACKUP_MANIFEST", "schema": "m11_checkpoint_backup_v1",
           "inventory": INPUTS, "inventory_sha256": hashlib.sha256((ROOT / INPUTS).read_bytes()).hexdigest(),
           "dest_root": str(dest), "pre_copy": pre, "commands": log, "rows": rows, "files": len(rows),
           "total_bytes": sum(x["dest_size"] for x in rows),
           "all_verified": len(rows) == 24 and all(x["verified"] for x in rows),
           "sources_unchanged": after == before and all(st_after[k]["size"] == st_before[k]["size"]
                                                         and st_after[k]["mtime"] == st_before[k]["mtime"]
                                                         for k in st_before),
           "originals": "read only via scp; never deleted, moved or replaced"}
    (dest / "BACKUP_MANIFEST.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    os.chmod(dest / "BACKUP_MANIFEST.json", 0o400)
    print(json.dumps({"all_verified": rec["all_verified"], "sources_unchanged": rec["sources_unchanged"],
                      "files": rec["files"], "total_bytes": rec["total_bytes"]}))
    return 0 if rec["all_verified"] and rec["sources_unchanged"] else 1


def check(a):
    """Gate evaluation only (no copy): prints the pre-copy gates for --dest."""
    runs = inventory()
    pre = gates_before(Path(a.dest), sum(r["checkpoint_size_bytes"] for r in runs), a.host)
    print(json.dumps(pre, indent=1, sort_keys=True))
    return 0 if all(pre["gates"].values()) else 1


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
    k = sub.add_parser("check")
    k.add_argument("--host", required=True)
    k.add_argument("--dest", required=True)
    a = ap.parse_args(argv)
    return {"plan": plan, "copy": copy, "check": check}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
