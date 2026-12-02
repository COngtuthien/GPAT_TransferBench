"""M11 post-closure backup of the immutable TEST output tree (single copy on the GPU-host HDD) to the laptop NVMe.

    python3 tools/m11_test_output_backup.py check  --host HOST --dest DIR      gates only, copies nothing
    python3 tools/m11_test_output_backup.py copy   --host HOST --dest DIR --owner-authorization M11_TEST_OUTPUT_BACKUP
    python3 tools/m11_test_output_backup.py verify --dest DIR                  independent re-verification (laptop only)

Scope: byte copy only. Never runs TEST inference, never imports gpatbench, never reads TEST face images, never
recomputes a score, threshold or metric. Sources are only read (sha256sum, stat, tar -c over ssh); never deleted, moved
or rewritten. The authoritative inventory is outputs/audit/M11_TEST/TEST_OUTPUT_ROOT_SHA256.txt as committed in the
M11 closure commit 01b2b98 (read with git show, not from the working tree).

Layout: DIR/student20261_gpat_m11_test_eval/<relative paths as in the source>  (files 0400, dirs 0700)
        DIR/BACKUP_MANIFEST.json (0400)
copy: gates G01-G10 -> mkdir DIR (must not exist) -> ssh tar -c | tar -x --keep-old-files (no overwrite) ->
      chmod -> verification by system sha256sum (+ python hashlib as a second implementation) against the source
      pre-copy hashes, the committed inventory and a post-copy source re-hash/stat -> manifest.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLOSURE_COMMIT = "01b2b982103fa1e59c6ca48b62ba8eee1f283aa0"
INVENTORY = "outputs/audit/M11_TEST/TEST_OUTPUT_ROOT_SHA256.txt"
CLOSURE_FILES = ["outputs/audit/M11_TEST/M11_TEST_EVALUATION_CLOSURE.json",
                 "outputs/audit/M11_TEST/M11_TEST_EVALUATION_CLOSURE.md",
                 "outputs/audit/M11_TEST/M11_TEST_EVALUATION_CLOSURE_SHA256.txt", INVENTORY]
ACTIVE_AUTHORITY = "configs/amendments/m11_previous_work_test_evaluation_authority.yaml"
ACTIVE_AUTHORITY_SHA256 = "a273ace2b75cb2e6168d972f43c70bf6ad10352269ac56682aaf7a8283669e8a"
SOURCE_ROOT = "/media/ext_data/student20261_gpat_m11_test_eval"
SOURCE_UUID = "608647d2-9cb0-45b0-b999-73c080ba909b"
TREE = "student20261_gpat_m11_test_eval"
EXPECTED_FILES = 169
FORBIDDEN_ROOTS = ("/home/cong/GPAT_TransferBench", "/media/cong/Data", "/home/cong/.venvs", "/home/cong/.claude",
                   "/home/cong/GPAT_TransferBench_checkpoint_backup/m10_selected_checkpoints")
RESERVE_BYTES = 1024 ** 3
AUTH = "M11_TEST_OUTPUT_BACKUP"


def now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def run(cmd, log, **kw):
    p = subprocess.run(cmd, capture_output=True, text=True, **kw)
    log.append({"command": " ".join(shlex.quote(c) for c in cmd), "exit_code": p.returncode, "utc": now(),
                "stderr": p.stderr.strip()[-500:]})
    return p


def git(*args) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True).stdout


def parse_sums(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        h, n = line.split("  ", 1)
        if n in out:
            raise SystemExit(f"duplicate path in inventory: {n}")
        out[n] = h
    return out


def closure_identity() -> dict:
    head = git("rev-parse", "HEAD").strip()
    anc = subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", CLOSURE_COMMIT, "HEAD"]).returncode
    files = {}
    for f in CLOSURE_FILES:
        committed = subprocess.run(["git", "-C", str(ROOT), "show", f"{CLOSURE_COMMIT}:{f}"], check=True,
                                   capture_output=True).stdout
        disk = (ROOT / f).read_bytes()
        files[f] = {"sha256_at_closure_commit": hashlib.sha256(committed).hexdigest(),
                    "sha256_on_disk": hashlib.sha256(disk).hexdigest(), "unchanged": committed == disk}
    changed_since = git("diff", "--name-only", CLOSURE_COMMIT, "HEAD", "--", "outputs/audit/M11_TEST",
                        ACTIVE_AUTHORITY).split()
    auth_sha = hashlib.sha256((ROOT / ACTIVE_AUTHORITY).read_bytes()).hexdigest()
    return {"closure_commit": CLOSURE_COMMIT, "head": head, "head_descends_from_closure": anc == 0,
            "closure_files": files, "m11_test_evidence_or_authority_changed_since_closure": changed_since,
            "active_authority": {"path": ACTIVE_AUTHORITY, "sha256": auth_sha,
                                 "matches_closure": auth_sha == ACTIVE_AUTHORITY_SHA256}}


def committed_inventory() -> dict:
    return parse_sums(git("show", f"{CLOSURE_COMMIT}:{INVENTORY}"))


def host_tree(host, log) -> dict:
    """Read-only: identity of the source device + sha256sum and stat of every entry under SOURCE_ROOT."""
    r = shlex.quote(SOURCE_ROOT)
    cmd = (f"set -e; cd {r}; echo HOST $(hostname); "
           f"echo MNT $(findmnt -no SOURCE,UUID,FSTYPE,TARGET --target {r}); "
           f"S=$(findmnt -no SOURCE --target {r}); D=$(lsblk -no PKNAME $S); "
           f"echo DISK $D $(lsblk -dno MODEL,SERIAL,TRAN /dev/$D | tr -s ' '); "
           "find . -mindepth 1 ! -type f ! -type d -printf 'OTHER %y %p\\n'; "
           "find . -mindepth 1 -type d -printf 'DIR %p\\n'; "
           "find . -type f -printf 'STAT %s|%T@|%C@|%i|%m|%n|%p\\n'; "
           "find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sed 's/^/SHA /'")
    p = run(["ssh", "-o", "BatchMode=yes", host, cmd], log)
    if p.returncode != 0:
        raise SystemExit(f"host read failed: {p.stderr}")
    t = {"host": None, "mount": None, "disk": None, "other": [], "dirs": [], "stat": {}, "sha": {}}
    for line in p.stdout.splitlines():
        tag, rest = line.split(" ", 1)
        if tag == "HOST":
            t["host"] = rest
        elif tag == "MNT":
            src, uuid, fstype, target = rest.split()
            t["mount"] = {"source": src, "uuid": uuid, "fstype": fstype, "target": target}
        elif tag == "DISK":
            t["disk"] = rest
        elif tag == "OTHER":
            t["other"].append(rest)
        elif tag == "DIR":
            t["dirs"].append(rest)
        elif tag == "STAT":
            size, mtime, ctime, ino, mode, nlink, path = rest.split("|", 6)
            t["stat"][path] = {"size": int(size), "mtime": mtime, "ctime": ctime, "inode": int(ino), "mode": mode,
                               "nlink": int(nlink)}
        elif tag == "SHA":
            h, n = rest.split("  ", 1)
            t["sha"][n] = h
    return t


def dest_device(path: Path) -> dict:
    src, uuid, fstype, target = subprocess.run(["findmnt", "-no", "SOURCE,UUID,FSTYPE,TARGET", "--target", str(path)],
                                               check=True, capture_output=True, text=True).stdout.split()
    pk = subprocess.run(["lsblk", "-no", "PKNAME", src], check=True, capture_output=True, text=True).stdout.strip()
    model = " ".join(subprocess.run(["lsblk", "-dno", "MODEL,SERIAL,TRAN", f"/dev/{pk}"], check=True,
                                    capture_output=True, text=True).stdout.split())
    return {"host": os.uname().nodename, "mount": {"source": src, "uuid": uuid, "fstype": fstype, "target": target},
            "disk": f"{pk} {model}"}


def gates(dest: Path, host: str, log: list) -> dict:
    g = {}
    g["G01_absolute_no_traversal"] = dest.is_absolute() and ".." not in dest.parts
    g["G02_no_symlink_in_path"] = not any(p.is_symlink() for p in [dest, *dest.parents]) \
        and os.path.realpath(dest) == str(dest)
    g["G03_not_project_or_m10_backup_root"] = not any(str(dest) == r or str(dest).startswith(r + "/")
                                                      for r in FORBIDDEN_ROOTS)
    g["G04_dest_does_not_exist"] = not os.path.lexists(dest)
    parent = dest.parent
    pst = os.stat(parent)
    g["G05_parent_private_and_user_owned"] = pst.st_uid == os.getuid() and (pst.st_mode & 0o077) == 0
    src = host_tree(host, log)
    total = sum(s["size"] for s in src["stat"].values())
    vfs = os.statvfs(parent)
    free = vfs.f_bavail * vfs.f_frsize
    g["G06_capacity"] = free > total + RESERVE_BYTES
    dd = dest_device(parent)
    g["G07_physically_distinct_device"] = (src["mount"]["uuid"] == SOURCE_UUID and dd["mount"]["uuid"] != SOURCE_UUID
                                           and dd["host"] != src["host"] and dd["disk"] != src["disk"])
    ident = closure_identity()
    g["G08_closure_intact"] = ident["head_descends_from_closure"] and all(
        f["unchanged"] for f in ident["closure_files"].values()) \
        and not ident["m11_test_evidence_or_authority_changed_since_closure"] \
        and ident["active_authority"]["matches_closure"]
    inv = committed_inventory()
    g["G09_source_only_regular_files_and_dirs"] = not src["other"] and len(src["stat"]) == EXPECTED_FILES \
        and set(src["stat"]) == set(src["sha"])
    g["G10_source_equals_committed_inventory"] = src["sha"] == inv and len(inv) == EXPECTED_FILES
    return {"gates": g, "source": src, "source_total_bytes": total, "dest_device": dd, "free_bytes": free,
            "reserve_bytes": RESERVE_BYTES, "closure_identity": ident, "committed_inventory": inv}


def local_tree(tree: Path, log: list) -> dict:
    """Independent verification path: system find + sha256sum (separate from the copy routine)."""
    p = run(["bash", "-c", "set -o pipefail; find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum"], log,
            cwd=tree)
    if p.returncode != 0:
        raise SystemExit("local sha256sum failed")
    sha = parse_sums(p.stdout)
    q = run(["find", ".", "-mindepth", "1", "-printf", "%y|%s|%T@|%m|%p\\n"], log, cwd=tree)
    entries = {}
    for line in q.stdout.splitlines():
        typ, size, mtime, mode, path = line.split("|", 4)
        entries[path] = {"type": typ, "size": int(size), "mtime": mtime, "mode": mode}
    return {"sha": sha, "entries": entries}


def pyhash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check(a):
    pre = gates(Path(a.dest), a.host, [])
    pre.pop("committed_inventory")
    pre["source"] = {k: v for k, v in pre["source"].items() if k not in ("stat", "sha")}
    print(json.dumps(pre, indent=1, sort_keys=True))
    return 0 if all(pre["gates"].values()) else 1


def copy(a):
    if a.owner_authorization != AUTH:
        print(f"refused: owner authorization {AUTH} is required", file=sys.stderr)
        return 3
    dest = Path(a.dest)
    log = []
    t_gate = now()
    pre = gates(dest, a.host, log)
    src_pre, inv = pre["source"], pre["committed_inventory"]
    if not all(pre["gates"].values()):
        print(json.dumps({"status": "M11_TEST_OUTPUT_BACKUP_BLOCKED",
                          "failed": [k for k, v in pre["gates"].items() if not v]}))
        return 3
    old = os.umask(0o077)
    try:
        os.mkdir(dest, 0o700)                     # fails if it exists: never overwrite
        tree = dest / TREE
        os.mkdir(tree, 0o700)
        t_copy0 = now()
        remote = ["ssh", "-o", "BatchMode=yes", a.host,
                  f"cd {shlex.quote(SOURCE_ROOT)} && tar --sort=name --format=pax -cf - ."]
        local = ["tar", "-x", "--keep-old-files", "--no-same-owner", "--no-same-permissions", "-f", "-",
                 "-C", str(tree)]
        ps = subprocess.Popen(remote, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        pl = subprocess.Popen(local, stdin=ps.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        ps.stdout.close()
        l_out, l_err = pl.communicate()
        s_err = ps.stderr.read()
        ps.wait()
        t_copy1 = now()
        log.append({"command": " ".join(shlex.quote(c) for c in remote) + " | " +
                    " ".join(shlex.quote(c) for c in local), "exit_code": [ps.returncode, pl.returncode],
                    "utc": t_copy1, "stderr": (s_err.decode() + l_err.decode()).strip()[-500:]})
        if ps.returncode != 0 or pl.returncode != 0:
            raise SystemExit(f"copy pipeline failed: ssh/tar-c={ps.returncode} tar-x={pl.returncode}")
        for dirpath, dirnames, filenames in os.walk(tree):
            os.chmod(dirpath, 0o700)
            for f in filenames:
                os.chmod(os.path.join(dirpath, f), 0o400)
        os.chmod(tree, 0o700)
    finally:
        os.umask(old)
    t_ver = now()
    loc = local_tree(tree, log)
    src_post = host_tree(a.host, log)
    rows = []
    for rel in sorted(inv):
        e = loc["entries"].get(rel, {})
        ph = pyhash(tree / rel) if (tree / rel).is_file() else None
        row = {"relative_path": rel[2:], "size": e.get("size"), "source_size": src_pre["stat"][rel]["size"],
               "sha256": loc["sha"].get(rel), "sha256_python_hashlib": ph, "source_sha256_pre": src_pre["sha"][rel],
               "source_sha256_post": src_post["sha"].get(rel), "committed_inventory_sha256": inv[rel],
               "dest_mode": e.get("mode"), "mtime_preserved": e.get("mtime") is not None and
               abs(float(e["mtime"]) - float(src_pre["stat"][rel]["mtime"])) < 1e-6}
        row["verified"] = (row["sha256"] == ph == row["source_sha256_pre"] == row["source_sha256_post"]
                           == row["committed_inventory_sha256"] and row["size"] == row["source_size"]
                           and e.get("type") == "f" and row["dest_mode"] == "400")
        rows.append(row)
    extra_files = sorted(set(loc["sha"]) - set(inv))
    missing = sorted(set(inv) - set(loc["sha"]))
    src_dirs = {d for d in src_pre["dirs"]}
    loc_dirs = {p for p, e in loc["entries"].items() if e["type"] == "d"}
    non_regular = sorted(p for p, e in loc["entries"].items() if e["type"] not in ("f", "d"))
    unchanged = src_post["sha"] == src_pre["sha"] and src_post["other"] == [] and set(src_post["stat"]) == set(
        src_pre["stat"]) and all(src_post["stat"][k][f] == src_pre["stat"][k][f] for k in src_pre["stat"]
                                 for f in ("size", "mtime", "ctime", "inode", "mode", "nlink"))
    checks = {
        "V01_every_file_verified": len(rows) == EXPECTED_FILES and all(r["verified"] for r in rows),
        "V02_no_missing_files": not missing,
        "V03_no_extra_files": not extra_files and not non_regular,
        "V04_directory_structure_preserved": loc_dirs == src_dirs,
        "V05_file_count_equal": len(loc["sha"]) == len(src_pre["sha"]) == EXPECTED_FILES,
        "V06_total_bytes_equal": sum(r["size"] or 0 for r in rows) == pre["source_total_bytes"],
        "V07_source_unchanged": unchanged,
        "V08_mtimes_preserved": all(r["mtime_preserved"] for r in rows),
        "V09_private_permissions": all(e["mode"] == "700" for e in loc["entries"].values() if e["type"] == "d")
        and (os.stat(dest).st_mode & 0o777) == 0o700 and (os.stat(tree).st_mode & 0o777) == 0o700,
    }
    status = "M11_TEST_OUTPUT_BACKUP_VERIFIED" if all(checks.values()) else "M11_TEST_OUTPUT_BACKUP_BLOCKED"
    rec = {"record": "M11_TEST_OUTPUT_BACKUP_MANIFEST", "schema": "m11_test_output_backup_v1", "status": status,
           "owner_authorization": AUTH,
           "scope": "byte copy of the existing M11 TEST output root; no TEST inference, no face image read, no "
                    "score/threshold/metric recomputation, no source modification",
           "closure_identity": pre["closure_identity"],
           "source": {"host": src_pre["host"], "root": SOURCE_ROOT, "mount": src_pre["mount"], "disk": src_pre["disk"],
                      "files": len(src_pre["sha"]), "dirs": len(src_pre["dirs"]) + 1,
                      "total_bytes": pre["source_total_bytes"]},
           "destination": {**pre["dest_device"], "root": str(dest), "tree": str(tree),
                           "files": len(loc["sha"]), "dirs": len(loc_dirs) + 1,
                           "total_bytes": sum(e["size"] for e in loc["entries"].values() if e["type"] == "f"),
                           "free_bytes_before": pre["free_bytes"]},
           "pre_copy_gates": pre["gates"], "checks": checks, "missing": missing, "extra": extra_files,
           "non_regular": non_regular,
           "timestamps_utc": {"gates": t_gate, "copy_start": t_copy0, "copy_end": t_copy1, "verification": t_ver,
                              "manifest": now()},
           "commands": log, "rows": rows,
           "verification_method": "system find+sha256sum on the destination (independent of tar), python hashlib as a "
                                  "second implementation, remote sha256sum+stat of the source before and after, "
                                  "committed inventory read from the closure commit with git show"}
    mpath = dest / "BACKUP_MANIFEST.json"
    with open(mpath, "x") as f:
        f.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    os.chmod(mpath, 0o400)
    print(json.dumps({"status": status, "checks": checks, "manifest": str(mpath),
                      "manifest_sha256": pyhash(mpath)}, indent=1))
    return 0 if status == "M11_TEST_OUTPUT_BACKUP_VERIFIED" else 1


def verify(a):
    """Laptop-only re-verification of DIR against the committed inventory and the manifest (no source access)."""
    dest = Path(a.dest)
    tree = dest / TREE
    log = []
    man = json.loads((dest / "BACKUP_MANIFEST.json").read_text())
    inv = committed_inventory()
    loc = local_tree(tree, log)
    res = {"record": "M11_TEST_OUTPUT_BACKUP_REVERIFICATION", "utc": now(), "dest": str(dest),
           "manifest_sha256": pyhash(dest / "BACKUP_MANIFEST.json"),
           "equal_committed_inventory": loc["sha"] == inv and len(inv) == EXPECTED_FILES,
           "equal_manifest": loc["sha"] == {"./" + r["relative_path"]: r["sha256"] for r in man["rows"]},
           "files": len(loc["sha"]),
           "total_bytes": sum(e["size"] for e in loc["entries"].values() if e["type"] == "f"),
           "closure_identity": closure_identity(), "commands": log}
    res["status"] = "PASS" if res["equal_committed_inventory"] and res["equal_manifest"] else "FAIL"
    text = json.dumps(res, indent=1, sort_keys=True) + "\n"
    if a.out:
        Path(a.out).write_text(text)
    print(text, end="")
    return 0 if res["status"] == "PASS" else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("check")
    k.add_argument("--host", required=True)
    k.add_argument("--dest", required=True)
    c = sub.add_parser("copy")
    c.add_argument("--host", required=True)
    c.add_argument("--dest", required=True)
    c.add_argument("--owner-authorization", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--dest", required=True)
    v.add_argument("--out")
    a = ap.parse_args(argv)
    return {"check": check, "copy": copy, "verify": verify}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
