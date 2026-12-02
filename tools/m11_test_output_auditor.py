"""M11 independent output auditor for the 24 per-detector evaluations (TEST after authorization; VAL replay now).

    python3 tools/m11_test_output_auditor.py --split VAL --runs-root <val-replay dir> --out <audit.json>
    python3 tools/m11_test_output_auditor.py --split TEST --out <audit.json>         (ACTIVE TEST authority required)

Independence: imports nothing from gpatbench. Metric core = the stdlib functions of tools/m11_m10_closure_verifier.py
(sorted-sweep threshold, tie-grouped rank AUC, stable sigmoid) plus its own APCER/BPCER counting, EER line
intersection, TPR@FPR enumeration, subgroup tables and frame-level rates. For every frozen detector it checks:
  O01 outputs present (scores.parquet, evaluation.json, predictions.parquet, provenance.json, firewall_report.json,
      run_status.json) and scores hash == provenance; exactly the 24 detector directories exist (one evaluation each)
  O02 provenance == frozen inventory (group, seed, track, checkpoint file/state SHA256, threshold hex, epoch)
  O03 every score row: identity columns, p_frame == sigmoid(logit), unique sample ids, expected per-dataset counts
  O04 all video-level metrics at the frozen threshold equal evaluation.json exactly (rationals)
  O05 dataset-wise, attack_macro and SiW-Mv2 raw tables equal evaluation.json
  O06 frame-level diagnostics (D9) equal evaluation.json
  O07 predictions.parquet: one row per scored frame, threshold column = frozen threshold, pred columns consistent
  O08 firewall: 0 violations, 0 listings, distinct faces opened == frames; no atime change; run COMPLETE, exit status
With --report-dir (the tools/m11_test_report.py output) it also audits the report (owner rulings R2, R4, R5):
  B01 every one of the 10,000 bootstrap replicates of every (detector, metric) re-derived from the saved scores with an
      independent implementation of the R2 protocol (own cluster table, own PCG64 draws counted with Counter, ACER from
      cluster-count matrix products, AUC from a pos x neg kernel matrix) equals bootstrap_replicates.parquet bit for bit
  B02 point estimates, percentile bounds (numpy.quantile 'linear'), valid/undefined counts and RNG identities in T06e
      equal the re-derivation; undefined replicates are never dropped (N/A when any is undefined)
  B03 the A01 E06b - E06c appendix equals the per-run video metrics, carries both track labels and the caveat
  B04 T06/T06b per-seed values and mean / sample SD equal the per-run evaluations; E06b only in its own tables
"""
import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("m11_cv", ROOT / "tools/m11_m10_closure_verifier.py")
CV = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CV)

INPUTS = "configs/amendments/m11_previous_work_test_evaluation_inputs.yaml"
ACTIVE = "configs/amendments/m11_previous_work_test_evaluation_authority.yaml"
TEST_ROOT = "/media/ext_data/student20261_gpat_m11_test_eval"
DATASETS = ("casia_fasd", "msu_mfsd", "siwmv2")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fr(s):
    """Stored serialisation {"exact": "n/d", "float": x} | int | None -> Fraction | None."""
    if s is None:
        return None
    if isinstance(s, dict):
        return Fraction(s["exact"])
    return Fraction(s)


def rates(y, s, t):
    nl, ns = y.count(0), y.count(1)
    fn = sum(1 for a, b in zip(y, s) if a == 1 and b < t)
    fp = sum(1 for a, b in zip(y, s) if a == 0 and b >= t)
    ap = Fraction(fn, ns) if ns else None
    bp = Fraction(fp, nl) if nl else None
    return ap, bp, fn, fp


def candidates(s):
    u = sorted(set(s))
    return sorted({(a + b) / 2.0 for a, b in zip(u, u[1:])} | {0.0, 1.0})


def eer(y, s):
    pts = [rates(y, s, t)[:2] for t in candidates(s)]
    for a, b in pts:
        if a == b:
            return a
    for (a0, b0), (a1, b1) in zip(pts, pts[1:]):
        if a0 - b0 < 0 < a1 - b1:
            lam = (b0 - a0) / ((a1 - a0) - (b1 - b0))
            return a0 + lam * (a1 - a0)
    return None


def tpr_at(y, s, x):
    ok = [1 - a for a, b in (rates(y, s, t)[:2] for t in candidates(s)) if b <= Fraction(x)]
    return max(ok) if ok else None


def video_block(y, s, t):
    ap, bp, fn, fp = rates(y, s, t)
    ns, nl = y.count(1), y.count(0)
    tp = ns - fn
    out = {"APCER": ap, "BPCER": bp, "ACER": (ap + bp) / 2, "AUC": CV.rank_auc(y, s), "EER": eer(y, s),
           "accuracy": Fraction(tp + nl - fp, ns + nl), "balanced_accuracy": 1 - (ap + bp) / 2,
           "F1_spoof": Fraction(2 * tp, 2 * tp + fp + fn) if (2 * tp + fp + fn) else None,
           "TPR@FPR=1%": tpr_at(y, s, "0.01"), "TPR@FPR=5%": tpr_at(y, s, "0.05")}
    return out


def audit_run(d: Path, run: dict, split: str, counts: dict, vocab: list, siw: dict) -> dict:
    import pyarrow.parquet as pq
    g = {}
    names = ("scores.parquet", "evaluation.json", "predictions.parquet", "provenance.json", "firewall_report.json",
             "run_status.json")
    g["O01_outputs_present"] = all((d / n).is_file() for n in names)
    if not g["O01_outputs_present"]:
        return {"ok": False, "gates": g}
    P = json.loads((d / "provenance.json").read_text())
    EV = json.loads((d / "evaluation.json").read_text())
    raw = (d / "scores.parquet").read_bytes()
    g["O01_outputs_present"] = sha(raw) == P["scores_sha256"] \
        and P["outputs_sha256"]["evaluation.json"] == sha((d / "evaluation.json").read_bytes()) \
        and P["outputs_sha256"]["predictions.parquet"] == sha((d / "predictions.parquet").read_bytes())
    g["O02_provenance_frozen"] = (P["group"], P["seed"], P["track_id"], P["checkpoint_file_sha256"],
                                  P["checkpoint_state_sha256"], P["frozen_val_threshold_hex"], P["selected_epoch"]) == \
        (run["group"], run["detector_seed"], run["track_id"], run["checkpoint_file_sha256"],
         run["checkpoint_state_sha256"], run["frozen_val_threshold_hex"], run["selected_epoch"])
    rows = pq.read_table(io.BytesIO(raw)).to_pylist()
    ids = [r["sample_id"] for r in rows]
    t = float.fromhex(run["frozen_val_threshold_hex"])
    ident = {(r["method_id"], r["seed"], r["track_id"], r["checkpoint_file_sha256"], r["split"]) for r in rows}
    obs = {}
    vids = CV.videos_from_frames(rows)
    for ds in DATASETS:
        vv = {k: v for k, v in vids.items() if k[0] == ds}
        obs[ds] = {"frames": sum(v[2] for v in vv.values()), "videos": len(vv),
                   "live_videos": sum(1 for v in vv.values() if v[0] == 0),
                   "spoof_videos": sum(1 for v in vv.values() if v[0] == 1)}
    g["O03_score_rows"] = ident == {(run["group"], run["detector_seed"], run["track_id"], run["checkpoint_file_sha256"],
                                     split)} and len(set(ids)) == len(ids) and ids == sorted(ids) \
        and all(CV.sigmoid(float.fromhex(r["logit_hex"])) == r["p_frame"] for r in rows) and obs == counts
    keys = sorted(vids)
    y = [vids[k][0] for k in keys]
    s = [vids[k][1] for k in keys]
    vb = video_block(y, s, t)
    stored = EV["video_level"]
    g["O04_video_metrics"] = all(fr(stored[k]) == v for k, v in vb.items()) and EV["threshold_hex"] == t.hex()
    # subgroups
    sub_ok = True
    for ds in DATASETS:
        idx = [i for i, k in enumerate(keys) if k[0] == ds]
        yi, si = [y[i] for i in idx], [s[i] for i in idx]
        st = EV["dataset_wise"][ds]
        if not idx:
            sub_ok &= st["status"] == "N/A" and st["reason"] == "ABSENT_IN_SPLIT"
            continue
        ap, bp, _, _ = rates(yi, si, t)
        both = 0 in yi and 1 in yi
        sub_ok &= fr(st["APCER"]) == ap and fr(st["BPCER"]) == bp \
            and fr(st["ACER"]) == ((ap + bp) / 2 if both else None) \
            and fr(st["AUC"]) == (CV.rank_auc(yi, si) if both else None)
    meta = {}
    for r in rows:
        meta.setdefault((r["dataset"], r["video_id"]), (r["attack_macro"], r["attack_raw"]))
    spoof = [(k, meta[k]) for k, yy in zip(keys, y) if yy == 1]
    sv = dict(zip(keys, s))
    am_rows = {x["attack_macro"]: x for x in EV["attack_macro_apcer"]["rows"]}
    if all(m in vocab for _, (m, _) in spoof):
        for m in vocab:
            vv = [k for k, (mm, _) in spoof if mm == m]
            n = sum(1 for k in vv if sv[k] < t)
            sub_ok &= (am_rows[m]["denominator"], am_rows[m]["numerator"]) == ((len(vv), n) if vv else (0, None))
    else:
        sub_ok &= EV["attack_macro_apcer"]["status"] == "INVALID"
    siw_spoof = [(k, mr) for k, mr in spoof if k[0] == "siwmv2"]
    raw_rows = {x["attack_raw"]: x for x in EV["siwmv2_raw_type_apcer"]["rows"]}
    if all(r in siw and siw[r] == m for _, (m, r) in siw_spoof):
        for tok in siw:
            vv = [k for k, (_, r) in siw_spoof if r == tok]
            n = sum(1 for k in vv if sv[k] < t)
            sub_ok &= (raw_rows[tok]["denominator"], raw_rows[tok]["numerator"]) == ((len(vv), n) if vv else (0, None))
    else:
        sub_ok &= EV["siwmv2_raw_type_apcer"]["status"] == "N/A"
    g["O05_subgroups"] = bool(sub_ok)
    fy = [r["y_true"] for r in rows]
    fs = [r["p_frame"] for r in rows]
    fa, fb, ffn, ffp = rates(fy, fs, t)
    ftp = fy.count(1) - ffn
    fl = EV["frame_level"]
    g["O06_frame_level"] = fr(fl["APCER"]) == fa and fr(fl["BPCER"]) == fb and fr(fl["ACER"]) == (fa + fb) / 2 \
        and fr(fl["F1_spoof"]) == Fraction(2 * ftp, 2 * ftp + ffp + ffn) \
        and fr(fl["AUC"]) == CV.rank_auc(fy, fs) and fr(fl["EER"]) == eer(fy, fs)
    pr = pq.read_table(d / "predictions.parquet").to_pylist()
    g["O07_predictions"] = [r["sample_id"] for r in pr] == ids and all(
        r["threshold"] == t and r["pred_frame"] == int(r["p_frame"] >= t)
        and r["pred_video"] == int(sv[(r["dataset"], r["video_id"])] >= t)
        and r["video_score"] == sv[(r["dataset"], r["video_id"])] and r["track_id"] == run["track_id"] for r in pr)
    FW = json.loads((d / "firewall_report.json").read_text())
    RS = json.loads((d / "run_status.json").read_text())
    g["O08_firewall_and_status"] = FW["violation_count"] == 0 and FW["listing_attempts"] == 0 \
        and FW["distinct_files_opened"] == len(rows) == FW["allowlist_size"] and RS["status"] == "COMPLETE" \
        and RS["reader"]["atime_changed_files"] == 0 and RS["reader"]["distinct_files"] == len(rows)
    return {"ok": all(g.values()), "gates": g, "frames": len(rows), "videos": len(keys),
            "scores_sha256": P["scores_sha256"]}


BS_ORDER = ("casia_fasd", "msu_mfsd", "siwmv2")
BS_KEY = {"casia_fasd": "subject_id_global", "msu_mfsd": "subject_id_global", "siwmv2": "content_group_id"}


def bootstrap_rederive(rows, t, group, seed, n_rep=10000):
    """Independent R2 re-derivation -> {metric: [value or None] * n_rep}."""
    import numpy as np
    from collections import Counter
    vids = CV.videos_from_frames(rows)
    cl = {}
    for r in rows:
        cl[(r["dataset"], r["video_id"])] = r[BS_KEY[r["dataset"]]]
    keys = sorted(vids)
    clusters = {ds: sorted({cl[k] for k in keys if k[0] == ds}, key=str) for ds in BS_ORDER}
    clusters = {d: c for d, c in clusters.items() if c}
    cols, off = {}, 0
    for d, cs in clusters.items():
        cols.update({(d, c): off + j for j, c in enumerate(cs)})
        off += len(cs)
    vcol = [cols[(k[0], cl[k])] for k in keys]
    y = [vids[k][0] for k in keys]
    s = [vids[k][1] for k in keys]
    C = np.zeros((off, 4), dtype=np.float64)                    # spoof, spoof->live, live, live->spoof per cluster
    for c, yy, ss in zip(vcol, y, s):
        if yy == 1:
            C[c, 0] += 1
            C[c, 1] += ss < t
        else:
            C[c, 2] += 1
            C[c, 3] += ss >= t
    pos = [i for i, yy in enumerate(y) if yy == 1]
    neg = [i for i, yy in enumerate(y) if yy == 0]
    K = np.array([[2.0 if s[p] > s[n] else 1.0 if s[p] == s[n] else 0.0 for n in neg] for p in pos])
    out = {}
    for metric in ("ACER", "AUC"):
        dom = f"gpatbench.m11.bootstrap.v1|{group}|{seed}|{metric}"
        rng = np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(dom.encode()).digest(), "big")))
        Mx = np.zeros((n_rep, off), dtype=np.float64)
        for b in range(n_rep):
            o = 0
            for d, cs in clusters.items():
                for j, k in Counter(rng.integers(0, len(cs), size=len(cs)).tolist()).items():
                    Mx[b, o + j] = k
                o += len(cs)
        if metric == "ACER":
            T = np.rint(Mx @ C).astype(np.int64).tolist()
            out[metric] = [None if ns == 0 or nl == 0 else (fn * nl + fp * ns) / (2 * ns * nl) for ns, fn, nl, fp in T]
        else:
            W = Mx[:, vcol]
            Wp, Wn = W[:, pos], W[:, neg]
            num = np.rint(((Wp @ K) * Wn).sum(1)).astype(np.int64).tolist()
            sp = np.rint(Wp.sum(1)).astype(np.int64).tolist()
            sn = np.rint(Wn.sum(1)).astype(np.int64).tolist()
            out[metric] = [None if a == 0 or b_ == 0 else n_ / (2 * a * b_) for n_, a, b_ in zip(num, sp, sn)]
    return out, {d: len(c) for d, c in clusters.items()}


def audit_report(report_dir: Path, runs_root: Path, inv: dict) -> dict:
    import numpy as np
    import pyarrow.parquet as pq
    rep = pq.read_table(report_dir / "bootstrap_replicates.parquet").to_pylist()
    got = {}
    for r in rep:
        got.setdefault((r["method_id"], r["seed"], r["metric"]), []).append((r["replicate"], r["value"]))
    T06e = {(r["method_id"], int(r["seed"]), r["metric"]): r
            for r in csv.DictReader(io.StringIO((report_dir / "T06e_bootstrap_ci_per_seed.csv").read_text()))}
    g = {"B01_replicates_rederived": True, "B02_ci_rederived": True}
    per_run = {}
    for run in inv["runs"]:
        G, S = run["group"], run["detector_seed"]
        rows = __import__("pyarrow.parquet", fromlist=["x"]).read_table(
            runs_root / G / f"seed_{S}" / "scores.parquet").to_pylist()
        t = float.fromhex(run["frozen_val_threshold_hex"])
        mine, ncl = bootstrap_rederive(rows, t, G, S)
        vids = CV.videos_from_frames(rows)
        y = [v[0] for v in vids.values()]
        s = [v[1] for v in vids.values()]
        ap_, bp_, _, _ = rates(y, s, t)
        point = {"ACER": float((ap_ + bp_) / 2), "AUC": float(CV.rank_auc(y, s))}
        for m in ("ACER", "AUC"):
            theirs = [v for _, v in sorted(got.get((G, S, m), []))]
            ok1 = theirs == mine[m] and len(theirs) == 10000
            und = sum(1 for v in mine[m] if v is None)
            row = T06e[(G, S, m)]
            if und:
                ok2 = row["status"] == "N/A" and row["reason"] == f"UNDEFINED_REPLICATES:{und}/10000"
            else:
                lo, up = np.quantile(np.array(mine[m]), [0.025, 0.975], method="linear").tolist()
                ok2 = row["status"] == "VALID" and float(row["ci95_lower"]) == lo and float(row["ci95_upper"]) == up
            ok2 = ok2 and float(row["point_estimate"]) == point[m] and int(row["n_resamples"]) == 10000 \
                and int(row["valid_replicates"]) == 10000 - und and int(row["undefined_replicates"]) == und \
                and row["rng_domain"] == f"gpatbench.m11.bootstrap.v1|{G}|{S}|{m}" \
                and row["rng_sha256"] == hashlib.sha256(row["rng_domain"].encode()).hexdigest() \
                and row["clusters_per_dataset"] == "; ".join(f"{d}={n}" for d, n in ncl.items())
            g["B01_replicates_rederived"] &= ok1
            g["B02_ci_rederived"] &= ok2
            per_run[f"{G}|{S}|{m}"] = {"replicates_equal": ok1, "ci_equal": ok2, "undefined": und}
    # B03 cross-track appendix
    ev = {(r["group"], r["detector_seed"]): json.loads((runs_root / r["group"] / f"seed_{r['detector_seed']}" /
                                                        "evaluation.json").read_text()) for r in inv["runs"]}
    a01 = list(csv.DictReader(io.StringIO((report_dir / "A01_E06b_vs_E06c_descriptive_cross_track.csv").read_text())))
    ok3 = len(a01) == 3 * 10 and all(r["E06b_track"] == "B_NATIVE_FULL_SECONDARY" and r["E06c_track"] ==
                                     "A_FAIR_COMMON_IDENTITY_FREE" and r["caveat"].startswith(
                                         "DESCRIPTIVE_CROSS_TRACK_DIAGNOSTIC_ONLY") for r in a01)
    for r in a01:
        b_ = fr(ev[("E06b", int(r["seed"]))]["video_level"][r["metric"]])
        c_ = fr(ev[("E06c", int(r["seed"]))]["video_level"][r["metric"]])
        ok3 &= (r["difference_exact"] == "N/A") if b_ is None or c_ is None else \
            Fraction(r["difference_exact"]) == b_ - c_
    g["B03_cross_track_appendix"] = ok3
    # B04 primary / secondary tables
    prim = list(csv.DictReader(io.StringIO((report_dir / "T06_downstream_resnet18_video_primary.csv").read_text())))
    sec = list(csv.DictReader(io.StringIO(
        (report_dir / "T06b_downstream_resnet18_video_E06b_native_secondary.csv").read_text())))
    ok4 = [r["method_id"] for r in sec] == ["E06b"] and "E06b" not in [r["method_id"] for r in prim]
    for r in prim + sec:
        for m in ("ACER", "AUC", "EER", "APCER", "BPCER"):
            vals = [fr(ev[(r["method_id"], S)]["video_level"][m]) for S in (42, 1337, 2026)]
            if any(v is None for v in vals):
                ok4 &= r[f"{m}_mean"] == ""
                continue
            fv = [float(v) for v in vals]
            mu = math.fsum(fv) / 3
            sd = math.sqrt(math.fsum((x - mu) ** 2 for x in fv) / 2)
            ok4 &= abs(float(r[f"{m}_mean"]) - mu) <= 1e-15 and abs(float(r[f"{m}_sd"]) - sd) <= 1e-15 \
                and [float(r[f"{m}_seed{S}"]) for S in (42, 1337, 2026)] == fv
    g["B04_tables_equal_runs"] = bool(ok4)
    return {"ok": all(g.values()), "gates": g, "per_run": per_run}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("TEST", "VAL"), required=True)
    ap.add_argument("--runs-root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report-dir")
    a = ap.parse_args(argv)
    if a.split == "TEST":
        p = ROOT / ACTIVE
        d = json.loads(p.read_text()) if p.is_file() else {}
        if d.get("status") != "OWNER_APPROVED_ACTIVE" or d.get("approved") is not True:
            print(json.dumps({"status": "REFUSED", "reason": "no ACTIVE M11 TEST authority"}))
            return 3
        runs_root = Path(TEST_ROOT)
    else:
        runs_root = Path(a.runs_root)
        if str(runs_root.resolve()).startswith(TEST_ROOT):
            print(json.dumps({"status": "REFUSED", "reason": "VAL audits never read the TEST root"}))
            return 3
    import yaml
    inv = json.loads((ROOT / INPUTS).read_text())
    ds = inv["dataset_split_authority"]
    cp = ROOT / ds["m3_split_counts"]["path"]
    assert sha(cp.read_bytes()) == ds["m3_split_counts"]["sha256"]
    counts = {r["dataset"]: {"frames": int(r["usable_samples"]), "videos": int(r["canonical_videos"]),
                             "live_videos": int(r["live_videos"]), "spoof_videos": int(r["spoof_videos"])}
              for r in csv.DictReader(io.StringIO(cp.read_text())) if r["split"] == a.split}
    am = ROOT / ds["attack_map"]["path"]
    assert sha(am.read_bytes()) == ds["attack_map"]["sha256"]
    doc = yaml.safe_load(am.read_text())
    vocab = sorted({v["attack_macro"] for m in doc["mapped"].values() for v in m.values()})
    siw = {k: v["attack_macro"] for k, v in doc["mapped"]["siwmv2"].items()}
    dirs = sorted(str(p.relative_to(runs_root)) for p in runs_root.glob("*/seed_*") if p.is_dir())
    want = sorted(f"{r['group']}/seed_{r['detector_seed']}" for r in inv["runs"])
    res = {"record": "M11_TEST_OUTPUT_AUDIT", "split": a.split, "runs_root": str(runs_root),
           "auditor_sha256": sha(Path(__file__).read_bytes()),
           "metric_core_sha256": sha((ROOT / "tools/m11_m10_closure_verifier.py").read_bytes()),
           "independence": "imports nothing from gpatbench", "exactly_24_detector_dirs": dirs == want, "runs": {}}
    for r in inv["runs"]:
        d = runs_root / r["group"] / f"seed_{r['detector_seed']}"
        try:
            res["runs"][f"{r['group']}|{r['detector_seed']}"] = audit_run(d, r, a.split, counts, vocab, siw)
        except Exception as e:                                  # noqa: BLE001 -- an exception is a failed gate
            res["runs"][f"{r['group']}|{r['detector_seed']}"] = {"ok": False, "error": repr(e)}
    n = sum(v["ok"] for v in res["runs"].values())
    res["runs_passed"] = n
    ok_report = True
    if a.report_dir:
        try:
            res["report_audit"] = audit_report(Path(a.report_dir), runs_root, inv)
        except Exception as e:                                  # noqa: BLE001
            res["report_audit"] = {"ok": False, "error": repr(e)}
        ok_report = res["report_audit"]["ok"]
    res["status"] = "PASS" if n == 24 and res["exactly_24_detector_dirs"] and ok_report else "FAIL"
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"status": res["status"], "runs_passed": n,
                      "report_gates": res.get("report_audit", {}).get("gates", res.get("report_audit", {}).get("error")),
                      "failed": {k: [g for g, ok in v.get("gates", {}).items() if not ok] or v.get("error")
                                 for k, v in res["runs"].items() if not v["ok"]}}))
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
