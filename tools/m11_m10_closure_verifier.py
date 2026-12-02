"""M11 independent verification of the committed M10 TRAIN/VAL matrix closure (aba6909). VAL evidence only.

Independence: this file imports nothing from gpatbench, tools/m10_matrix_closure.py or tools/m10_run_auditor.py. It
re-implements the frozen VAL rules itself with a different algorithm (sorted sweep with bisect for the section-15
threshold candidates, tie-grouped rank sums for AUC) and compares the result with the committed records:

  video score   arithmetic mean of the canonical video's frame probabilities (math.fsum / n), spec 15
  p_frame       sigmoid(logit) with the numerically stable two-branch form, spec 15
  decision      spoof iff score >= threshold (contract D4)
  threshold     min VAL video ACER over unique midpoints + {0, 1}; then min float |t - 0.5|; then smallest t (spec 15 + O2)
  selection     min VAL video ACER, then max VAL video AUC, then earliest epoch (contract D5)

Two phases (the same pattern as earlier family audits):

  collect  on the GPU host, read-only, no GPU, no TEST input:
             ssh HOST "cd /tmp && CUDA_VISIBLE_DEVICES= ~/workdir/envs/gpat-m8-downstream/bin/python -I -B - collect \
                       --out ~/workdir/m11_prep/m10_closure_collect.json" < tools/m11_m10_closure_verifier.py
           For each of the 24 run roots: a fresh `sha256sum`-format listing of every file, stat records (mode, uid, size,
           mtime_ns) of files and directories, and every one of the 40 VAL prediction parquets re-scored with the rules
           above (threshold, ACER, AUC, column consistency). Also the HDD mount identity and capacity.
  build    on the laptop (.venv: pyarrow): compares the collect output, the committed per-run evidence, the per-run
           audit records, the launch authority, the owner decisions and the committed closure record; re-scores the
           committed selected-epoch prediction copies; checks git ancestry/origin sync. Writes
           outputs/audit/M11_PREP/M10_CLOSURE_VERIFICATION.{json,md} and _SHA256.txt.

The verdict is M10_CLOSURE_INDEPENDENTLY_VERIFIED only if every gate of every run passes; otherwise
M10_CLOSURE_INCONSISTENT with the failing gates listed (fail closed).
"""
import argparse
import bisect
import hashlib
import json
import math
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

M10_ROOT = "/media/ext_data/student20261_gpat_m10_detectors"
GROUPS = ["E00", "E01", "E02", "E03", "E04", "E05", "E06b", "E06c"]
SEEDS = [42, 1337, 2026]
EPOCHS = 40
VAL_FRAMES, VAL_VIDEOS = 3121, 391
CLOSURE_COMMIT = "aba69097b2dd8291263c48a1317767332c696fa6"


# ------------------------------------------------------------------------------------------ independent VAL metrics
def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def videos_from_frames(rows):
    """rows: dicts with dataset, video_id, y_true, p_frame -> {(dataset, video_id): (y, score, n)}."""
    acc = {}
    for r in rows:
        acc.setdefault((r["dataset"], r["video_id"]), []).append(r)
    out = {}
    for k, fr in acc.items():
        ys = {f["y_true"] for f in fr}
        if len(ys) != 1 or ys.copy().pop() not in (0, 1):
            raise ValueError(f"video {k} has labels {ys}")
        out[k] = (ys.pop(), math.fsum(f["p_frame"] for f in fr) / len(fr), len(fr))
    return out


def sweep_threshold(y, s):
    """Section-15 + O2 threshold by a sorted sweep. Returns (threshold, acer Fraction, n_candidates)."""
    live = sorted(v for t, v in zip(y, s) if t == 0)
    spoof = sorted(v for t, v in zip(y, s) if t == 1)
    nl, ns = len(live), len(spoof)
    if not nl or not ns:
        raise ValueError("both classes needed")
    u = sorted(set(s))
    cands = sorted({(a + b) / 2.0 for a, b in zip(u, u[1:])} | {0.0, 1.0})
    best = None
    for t in cands:
        fn = bisect.bisect_left(spoof, t)                 # spoof with score < t -> predicted live
        fp = nl - bisect.bisect_left(live, t)             # live with score >= t -> predicted spoof
        acer = (Fraction(fn, ns) + Fraction(fp, nl)) / 2
        key = (acer, abs(t - 0.5), t)
        if best is None or key < best[0]:
            best = (key, t, acer)
    return best[1], best[2], len(cands)


def rank_auc(y, s):
    """AUC = P(spoof score > live score) + 1/2 P(equal), via average ranks over tie groups."""
    order = sorted(range(len(s)), key=lambda i: s[i])
    ranks = [Fraction(0)] * len(s)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and s[order[j + 1]] == s[order[i]]:
            j += 1
        r = Fraction(i + 1 + j + 1, 2)
        for k in range(i, j + 1):
            ranks[order[k]] = r
        i = j + 1
    npos = sum(1 for t in y if t == 1)
    nneg = len(y) - npos
    rs = sum(r for r, t in zip(ranks, y) if t == 1)
    return (rs - Fraction(npos * (npos + 1), 2)) / (npos * nneg)


def acer_at(y, s, t):
    nl = sum(1 for v in y if v == 0)
    ns = len(y) - nl
    fn = sum(1 for v, x in zip(y, s) if v == 1 and not x >= t)
    fp = sum(1 for v, x in zip(y, s) if v == 0 and x >= t)
    return (Fraction(fn, ns) + Fraction(fp, nl)) / 2


def score_prediction_table(rows):
    """Re-score one VAL prediction table (list of dicts as stored). Returns a JSON-safe summary."""
    issues = []
    ids = [r["sample_id"] for r in rows]
    if len(set(ids)) != len(ids):
        issues.append("duplicate sample_id")
    for r in rows:
        if r.get("logit_hex") is not None and sigmoid(float.fromhex(r["logit_hex"])) != r["p_frame"]:
            issues.append(f"p_frame != sigmoid(logit) for {r['sample_id']}")
            break
        if not (math.isfinite(r["p_frame"]) and 0.0 <= r["p_frame"] <= 1.0):
            issues.append(f"p_frame out of range {r['sample_id']}")
            break
    vids = videos_from_frames(rows)
    keys = sorted(vids)
    y = [vids[k][0] for k in keys]
    s = [vids[k][1] for k in keys]
    t, acer, ncand = sweep_threshold(y, s)
    auc = rank_auc(y, s)
    thr_col = {r["threshold"] for r in rows}
    stored_t = thr_col.pop() if len(thr_col) == 1 else None
    if stored_t is None:
        issues.append("threshold column not constant")
    else:
        for r in rows:
            vs = vids[(r["dataset"], r["video_id"])][1]
            if r["video_score"] != vs:
                issues.append(f"video_score mismatch {r['sample_id']}")
                break
            if r["pred_video"] != (1 if vs >= stored_t else 0) or r["pred_frame"] != (1 if r["p_frame"] >= stored_t else 0):
                issues.append(f"pred columns inconsistent with stored threshold {r['sample_id']}")
                break
    meta = {k: sorted({str(r[k]) for r in rows}) for k in ("method_id", "track_id", "evaluator_id", "seed",
                                                            "checkpoint_sha256", "split_manifest_sha256")}
    return {"frames": len(rows), "videos": len(vids), "threshold_hex": t.hex(), "acer": str(acer), "auc": str(auc),
            "candidates": ncand, "stored_threshold_hex": None if stored_t is None else float(stored_t).hex(),
            "stored_threshold_acer": None if stored_t is None else str(acer_at(y, s, stored_t)),
            "live_videos": y.count(0), "spoof_videos": y.count(1), "meta": meta, "issues": issues}


def read_parquet_rows(path):
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------------------------------- collect (host)
def collect(out):
    rec = {"tool": "m11_m10_closure_verifier.collect", "host": os.uname().nodename, "m10_root": M10_ROOT, "runs": {}}
    try:
        rec["mount"] = subprocess.run(["findmnt", "-no", "SOURCE,UUID,FSTYPE,OPTIONS", "--target", M10_ROOT],
                                      capture_output=True, text=True).stdout.strip()
        rec["df"] = subprocess.run(["df", "-B1", "--output=size,used,avail", M10_ROOT], capture_output=True,
                                   text=True).stdout.strip()
    except Exception as e:                                # noqa: BLE001
        rec["mount_error"] = repr(e)
    st = os.stat(M10_ROOT)
    rec["root_stat"] = {"mode": oct(st.st_mode & 0o7777), "uid": st.st_uid}
    for g in GROUPS:
        for s in SEEDS:
            root = Path(M10_ROOT) / g / f"seed_{s}"
            files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() or p.is_symlink())
            dirs = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_dir())
            listing = "".join(f"{sha_file(root / f)}  {f}\n" for f in files)
            stats = {}
            for f in [""] + dirs + files:
                p = root / f if f else root
                lst = os.lstat(p)
                stats[f or "."] = {"mode": oct(lst.st_mode), "uid": lst.st_uid, "size": lst.st_size,
                                   "mtime_ns": lst.st_mtime_ns, "symlink": p.is_symlink()}
            epochs = {}
            for e in range(EPOCHS):
                p = root / f"detector/predictions_val_epoch{e:02d}.parquet"
                if p.is_file():
                    epochs[str(e)] = score_prediction_table(read_parquet_rows(p))
            rec["runs"][f"{g}|{s}"] = {"listing": listing, "stats": stats, "epochs_rescored": epochs}
            print(f"collected {g} {s}: {len(files)} files, {len(epochs)} epochs", file=sys.stderr)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"out": out, "runs": len(rec["runs"])}))
    return 0


# --------------------------------------------------------------------------------------------------- build (laptop)
def parse_listing(text):
    out = {}
    for line in text.splitlines():
        if line.strip():
            h, f = line.split("  ", 1)
            out[f] = h
    return out


def git(repo, *a):
    return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True)


def build(repo, collected, out_prefix):
    import gzip
    repo = Path(repo)
    C = json.loads(Path(collected).read_text())
    auth_p = "configs/amendments/m10_resnet18_science_launch_authority.yaml"
    dec_p = "configs/amendments/m10_resnet18_owner_decisions.yaml"
    clo_p = "outputs/audit/M10_TRAIN_VAL_MATRIX_CLOSURE.json"
    A = json.loads((repo / auth_p).read_text())
    D = json.loads((repo / dec_p).read_text())
    CL = json.loads((repo / clo_p).read_text())
    global_gates = {}
    global_gates["authority_active_train_val_only"] = A["status"] == "OWNER_APPROVED_ACTIVE" and A["approved"] is True \
        and A["authorizes"]["test_evaluation"] is False and A["authorizes"]["scientific_train_val_execution"] is True
    global_gates["authority_binds_owner_decisions"] = A["bindings"]["owner_decisions"]["sha256"] == sha_file(repo / dec_p)
    global_gates["owner_decisions_approved"] = D["status"] == "OWNER_APPROVED" and D["approved"] is True
    global_gates["matrix_8x3_order"] = A["matrix"]["groups"] == GROUPS and A["matrix"]["seeds"] == SEEDS \
        and [(g, int(s)) for g, s in A["matrix"]["order"]] == [(g, s) for s in SEEDS for g in GROUPS]
    global_gates["tracks_equal_O7"] = A["matrix"]["tracks"] == D["O7_track_labels"]["mapping"] \
        and A["matrix"]["tracks"]["E06b"] == "B_NATIVE_FULL_SECONDARY" \
        and all(A["matrix"]["tracks"][g] == "A_FAIR_COMMON_IDENTITY_FREE" for g in GROUPS if g not in ("E00", "E06b"))
    global_gates["closure_status"] = CL["status"] == "M10_ALL_24_TRAIN_VAL_RUNS_COMPLETED_AND_AUDITED" \
        and CL["runs_completed_and_audited"] == 24 and CL["runs_total"] == 24 and CL["test_accessed"] is False \
        and len(CL["runs"]) == 24 and all(CL["gates"].values()) and len(CL["gates"]) == 24
    clo_sha_lines = parse_listing((repo / "outputs/audit/M10_TRAIN_VAL_MATRIX_CLOSURE_SHA256.txt").read_text())
    global_gates["closure_sha_file"] = {k: v for k, v in clo_sha_lines.items()} == {
        "outputs/audit/M10_TRAIN_VAL_MATRIX_CLOSURE.json": sha_file(repo / clo_p),
        "outputs/audit/M10_TRAIN_VAL_MATRIX_CLOSURE.md": sha_file(repo / "outputs/audit/M10_TRAIN_VAL_MATRIX_CLOSURE.md")}
    global_gates["closure_binds_authority"] = CL["launch_authority"]["sha256"] == sha_file(repo / auth_p)
    head = git(repo, "rev-parse", "HEAD").stdout.strip()
    global_gates["head_is_closure_or_descendant"] = git(repo, "merge-base", "--is-ancestor", CLOSURE_COMMIT,
                                                        "HEAD").returncode == 0
    closure_files_changed = git(repo, "diff", "--name-only", CLOSURE_COMMIT, "HEAD", "--",
                                "outputs/audit/M10_RUNS", "outputs/audit/M10_TRAIN_VAL_MATRIX_CLOSURE.json",
                                "outputs/audit/M10_TRAIN_VAL_MATRIX_CLOSURE.md", auth_p, dec_p).stdout.split()
    global_gates["closure_evidence_unchanged_since_aba6909"] = closure_files_changed == []
    global_gates["host_mount_uuid"] = D["O3_checkpoint_retention_and_output_root"]["filesystem_uuid"] in C.get("mount", "")
    global_gates["host_collect_24_runs"] = sorted(C["runs"]) == sorted(f"{g}|{s}" for g in GROUPS for s in SEEDS)

    runs, inventory = [], []
    for s in SEEDS:
        for g in GROUPS:
            key = f"{g}|{s}"
            ev = repo / f"outputs/audit/M10_RUNS/{g}_seed{s}"
            AU = json.loads((repo / f"outputs/audit/M10_RUNS/M10_{g}_SEED{s}_AUDIT.json").read_text())
            M = json.loads((ev / "evidence/run_manifest.json").read_text())
            SEL = json.loads((ev / "evidence/detector/selection.json").read_text())
            EP = json.loads((ev / "evidence/detector/epochs.json").read_text())
            BSF = json.loads((ev / "evidence/detector/best_so_far.json").read_text())
            FW = json.loads((ev / "evidence/firewall_report.json").read_text())
            EX = json.loads((ev / "evidence/exit_status.json").read_text())
            RS = json.loads((ev / "evidence/run_status.json").read_text())
            committed_listing = parse_listing((ev / "run_root_sha256.txt").read_text())
            closure_host = parse_listing((repo / f"outputs/audit/M10_RUNS/closure_host_listings/{g}_seed{s}.sha256")
                                         .read_text())
            H = C["runs"].get(key, {})
            fresh = parse_listing(H.get("listing", ""))
            cr = next((r for r in CL["runs"] if r["group"] == g and r["seed"] == s), None)
            ck = M["checkpoint"]
            sel = SEL["selected_epoch"]
            ck_rel = f"detector/checkpoint_epoch{sel:02d}.pt"
            pred_rel = f"detector/predictions_val_epoch{sel:02d}.parquet"
            ck_abs = f"{M10_ROOT}/{g}/seed_{s}/{ck_rel}"
            chk = {}
            # audit record
            chk["audit_pass_30_of_30"] = AU["status"] == "PASS" and AU["gates_passed"] == AU["gates_total"] == 30 \
                and AU["failed_gates"] == [] and all(v.get("pass", v.get("ok", True)) if isinstance(v, dict) else bool(v)
                                                     for v in AU["gates"].values()) \
                and AU["label"] == "SCIENTIFIC" and AU["group"] == g and AU["seed"] == s \
                and AU["auditor_sha256"] == A["bindings"]["auditor"]["sha256"]
            # identity and provenance
            chk["manifest_identity"] = M["method_id"] == g and M["detector_seed"] == s and M["label"] == "SCIENTIFIC" \
                and M["track_id"] == D["O7_track_labels"]["mapping"][g] \
                and M["source_commit"] == A["bindings"]["source"]["commit"] \
                and M["code_sha256"] == A["bindings"]["source"]["code_sha256"] \
                and M["environment"]["lock_sha256"] == A["bindings"]["environment"]["lock_sha256"] \
                and all(M["environment"][k] == v for k, v in A["bindings"]["environment"]["expected"].items())
            chk["bank_binding"] = (M["bank_seed"] is None and M["synthetic_bank"] is None) if g == "E00" else \
                (M["bank_seed"] == s and M["synthetic_bank"]["manifest_sha256"] == A["bank_families"][g]["banks"][str(s)])
            chk["execution_commit_ancestor"] = git(repo, "merge-base", "--is-ancestor", M["execution_commit"],
                                                   CLOSURE_COMMIT).returncode == 0
            chk["run_completed_exit_0"] = RS["status"] == "COMPLETED" and EX["exit_code"] == 0 and EX["error"] is None \
                and EX["run_id"] == M["run_id"]
            # TEST firewall
            chk["no_test_access"] = M["test_accessed"] is False and SEL["test_used"] is False \
                and FW["violation_count"] == 0 and FW["listing_attempts"] == 0 and FW["violations"] == []
            # 40-epoch history
            eps = [e["epoch"] for e in EP]
            chk["epochs_0_to_39"] = eps == list(range(EPOCHS)) and all(
                e["val_frames"] == VAL_FRAMES and e["val_videos"] == VAL_VIDEOS for e in EP) \
                and M["epochs"] == EPOCHS and M["total_steps"] == 7000 \
                and M["optimizer_steps_applied"] + M["optimizer_steps_skipped"] == 7000 \
                and sum(e["optimizer_steps_applied"] + e["optimizer_steps_skipped"] for e in EP) == 7000
            steps_gz = ev / "evidence/detector/steps.jsonl.gz"
            raw_steps = gzip.decompress(steps_gz.read_bytes())
            step_idx = [json.loads(l)["step"] for l in raw_steps.splitlines() if l.strip()]
            chk["steps_7000_match_listing"] = step_idx == list(range(7000)) \
                and hashlib.sha256(raw_steps).hexdigest() == committed_listing.get("detector/steps.jsonl")
            # every epoch's prediction file exists on the host with its recorded hash and re-scores to its record
            resc = H.get("epochs_rescored", {})
            ep_ok, ep_bad = True, []
            for e in EP:
                r = resc.get(str(e["epoch"]))
                prel = f"detector/predictions_val_epoch{e['epoch']:02d}.parquet"
                ok = r is not None and not r["issues"] and r["frames"] == VAL_FRAMES and r["videos"] == VAL_VIDEOS \
                    and r["threshold_hex"] == e["threshold_hex"] and r["stored_threshold_hex"] == e["threshold_hex"] \
                    and Fraction(r["acer"]) == Fraction(e["val_acer"]) and Fraction(r["auc"]) == Fraction(e["val_auc"]) \
                    and fresh.get(prel) == e["predictions_sha256"] == committed_listing.get(prel) \
                    and r["meta"]["method_id"] == [g] and r["meta"]["seed"] == [str(s)] \
                    and r["meta"]["track_id"] == [D["O7_track_labels"]["mapping"][g]] \
                    and r["meta"]["evaluator_id"] == ["resnet18"] \
                    and r["meta"]["split_manifest_sha256"] == [A["data"]["split_v1"]]
                ep_ok &= ok
                if not ok:
                    ep_bad.append(e["epoch"])
            chk["all_40_val_prediction_files_rescored"] = ep_ok and len(resc) == EPOCHS
            # D5 selection, re-derived
            win = min(EP, key=lambda e: (Fraction(e["val_acer"]), -Fraction(e["val_auc"]), e["epoch"]))
            chk["selection_rederived_D5"] = win["epoch"] == sel == ck["epoch"] == BSF["epoch"] \
                and win["threshold_hex"] == SEL["frozen_val_threshold_hex"] == BSF["threshold_hex"] \
                and float.fromhex(SEL["frozen_val_threshold_hex"]) == SEL["frozen_val_threshold"] \
                and Fraction(SEL["val_acer"]) == Fraction(win["val_acer"]) and Fraction(SEL["val_auc"]) == Fraction(win["val_auc"])
            # committed selected predictions copy, re-scored on the laptop
            cp = ev / "evidence" / pred_rel
            loc = score_prediction_table(read_parquet_rows(cp)) if cp.is_file() else None
            chk["selected_predictions_rescored_locally"] = loc is not None and not loc["issues"] \
                and sha_file(cp) == committed_listing.get(pred_rel) \
                and loc["threshold_hex"] == SEL["frozen_val_threshold_hex"] \
                and loc["stored_threshold_hex"] == SEL["frozen_val_threshold_hex"] \
                and Fraction(loc["acer"]) == Fraction(SEL["val_acer"]) and Fraction(loc["auc"]) == Fraction(SEL["val_auc"]) \
                and loc["meta"]["checkpoint_sha256"] == [ck["state_sha256"]]
            # checkpoint identity
            pts = sorted(f for f in fresh if f.endswith(".pt"))
            chk["single_selected_checkpoint"] = pts == [ck_rel] == [ck["path"]] \
                and sorted(f for f in committed_listing if f.endswith(".pt")) == [ck_rel]
            chk["checkpoint_sha256_consistent"] = fresh.get(ck_rel) == committed_listing.get(ck_rel) \
                == closure_host.get(ck_rel) == ck["file_sha256"] == SEL["checkpoint_file_sha256"] \
                == BSF["checkpoint_file_sha256"] and ck["state_sha256"] == SEL["checkpoint_state_sha256"] \
                == BSF["state_sha256"] and next(x for x in EP if x["epoch"] == sel)["state_sha256"] == ck["state_sha256"]
            # no mutation since the closure: fresh host listing == committed listing == closure host listing
            chk["run_root_unchanged_since_closure"] = fresh == committed_listing == closure_host and len(fresh) > 0
            stt = H.get("stats", {})
            chk["permissions_private"] = bool(stt) and stt["."]["mode"] == oct(0o40700) \
                and not any(v["symlink"] for v in stt.values()) and len({v["uid"] for v in stt.values()}) == 1
            # closure record entry
            chk["closure_record_matches"] = cr is not None and cr["status"] == "COMPLETED_AND_AUDITED" \
                and cr["checkpoint_file_sha256"] == ck["file_sha256"] and cr["checkpoint_state_sha256"] == ck["state_sha256"] \
                and cr["selected_epoch"] == sel and cr["frozen_val_threshold_hex"] == SEL["frozen_val_threshold_hex"] \
                and cr["track_id"] == M["track_id"] and cr["run_id"] == M["run_id"] and cr["checkpoint_path"] == ck_abs \
                and cr["audit_record_sha256"] == sha_file(repo / f"outputs/audit/M10_RUNS/M10_{g}_SEED{s}_AUDIT.json") \
                and cr["execution_commit"] == M["execution_commit"] and CL["gates"][key] is True
            ok = all(chk.values())
            runs.append({"group": g, "seed": s, "run_id": M["run_id"], "ok": ok, "checks": chk,
                         "failed": sorted(k for k, v in chk.items() if not v), "epochs_not_rescored": ep_bad})
            inventory.append({"group": g, "seed": s, "track_id": M["track_id"], "run_id": M["run_id"],
                              "execution_commit": M["execution_commit"], "selected_epoch": sel,
                              "frozen_val_threshold_hex": SEL["frozen_val_threshold_hex"],
                              "frozen_val_threshold": SEL["frozen_val_threshold"],
                              "val_acer": SEL["val_acer"], "val_auc": SEL["val_auc"],
                              "checkpoint_path": ck_abs, "checkpoint_file_sha256": ck["file_sha256"],
                              "checkpoint_state_sha256": ck["state_sha256"],
                              "checkpoint_size_bytes": stt.get(ck_rel, {}).get("size"),
                              "checkpoint_mode": stt.get(ck_rel, {}).get("mode"),
                              "bank_manifest_sha256": None if g == "E00" else M["synthetic_bank"]["manifest_sha256"],
                              "selected_predictions_sha256": committed_listing.get(pred_rel),
                              "audit_record_sha256": sha_file(repo / f"outputs/audit/M10_RUNS/M10_{g}_SEED{s}_AUDIT.json")})
    n_ok = sum(r["ok"] for r in runs)
    all_ok = n_ok == 24 and all(global_gates.values())
    rec = {"record": "M11_M10_CLOSURE_VERIFICATION", "schema": "m11_m10_closure_verification_v1",
           "status": "M10_CLOSURE_INDEPENDENTLY_VERIFIED" if all_ok else "M10_CLOSURE_INCONSISTENT",
           "scope": "VAL evidence only; no TEST input read; checkpoints and data only hashed/stat'ed (read-only)",
           "head": head, "closure_commit": CLOSURE_COMMIT,
           "independence": "imports nothing from gpatbench, m10_matrix_closure or m10_run_auditor; threshold by sorted "
                           "sweep, AUC by tie-grouped rank sums",
           "collected": {"path": str(collected), "sha256": sha_file(collected), "host": C.get("host"),
                         "mount": C.get("mount"), "df": C.get("df"), "root_stat": C.get("root_stat")},
           "global_gates": global_gates, "runs_verified": n_ok, "runs_total": 24, "runs": runs,
           "checkpoint_total_bytes": sum(i["checkpoint_size_bytes"] or 0 for i in inventory),
           "inventory": inventory}
    out = repo / out_prefix
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{out}.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    md = [f"# M10 closure — independent M11 verification\n", f"Status: **{rec['status']}** ({n_ok}/24 runs; "
          f"global gates {sum(global_gates.values())}/{len(global_gates)})\n",
          "VAL evidence only. TEST was not read. Checkpoints were only hashed and stat'ed.\n", "## Global gates\n"]
    md += [f"- {'PASS' if v else 'FAIL'} `{k}`" for k, v in global_gates.items()]
    md += ["", "## Runs", "", "| Group | Seed | Track | Epoch | Threshold (hex) | VAL ACER | Checkpoint SHA256 | Checks |",
           "|---|---|---|---|---|---|---|---|"]
    for i, r in zip(inventory, runs):
        md.append(f"| {i['group']} | {i['seed']} | {i['track_id']} | {i['selected_epoch']} | "
                  f"`{i['frozen_val_threshold_hex']}` | {i['val_acer']} | `{i['checkpoint_file_sha256']}` | "
                  f"{sum(r['checks'].values())}/{len(r['checks'])}{'' if r['ok'] else ' FAIL ' + ','.join(r['failed'])} |")
    md += ["", f"Checkpoint bytes total: {rec['checkpoint_total_bytes']} (single copy on HDD UUID "
               f"{D['O3_checkpoint_retention_and_output_root']['filesystem_uuid']}).", ""]
    Path(f"{out}.md").write_text("\n".join(md))
    rel = lambda p: Path(p).relative_to(repo) if Path(p).is_relative_to(repo) else Path(p)   # noqa: E731
    Path(f"{out}_SHA256.txt").write_text("".join(f"{sha_file(p)}  {rel(p)}\n" for p in (f"{out}.json", f"{out}.md")))
    print(json.dumps({"status": rec["status"], "runs_verified": n_ok,
                      "global_failed": [k for k, v in global_gates.items() if not v],
                      "run_failures": {f"{r['group']}|{r['seed']}": r["failed"] for r in runs if not r["ok"]}}))
    return 0 if all_ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--out", required=True)
    b = sub.add_parser("build")
    b.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]) if "__file__" in globals() else ".")
    b.add_argument("--collected", required=True)
    b.add_argument("--out-prefix", default="outputs/audit/M11_PREP/M10_CLOSURE_VERIFICATION")
    a = ap.parse_args(argv)
    if a.cmd == "collect":
        return collect(os.path.expanduser(a.out))
    return build(a.repo, a.collected, a.out_prefix)


if __name__ == "__main__":
    raise SystemExit(main())
