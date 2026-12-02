"""M12 read-only analysis of the completed, audited M11 previous-work TEST evaluation (laptop, stdlib only).

    python3 tools/m12_previous_work_analysis.py            writes outputs/audit/M12_ANALYSIS/M12_RESULT_SUMMARY_MANIFEST.json
                                                          and outputs/audit/M12_ANALYSIS/M12_RESULT_TABLES.md

Inputs (committed, audited; every one is hash-checked against the M11 closure before use):
  outputs/audit/M11_TEST/report/*.csv                    qualified report tables (REPORT_1af2c32)
  outputs/audit/M11_TEST/runs/<G>_seed<S>/evaluation.json audited per-run evaluation records (exact counts)
  outputs/audit/M11_TEST/M11_TEST_EVALUATION_CLOSURE.json
  outputs/audit/M10_TRAIN_VAL_MATRIX_CLOSURE.json         VAL selection values (TRAIN/VAL only)
  outputs/audit/M3_SPLIT_COUNTS.csv                       split composition

It never opens scores.parquet, the TEST output root, a checkpoint, a face image or the TEST manifest; it runs no model
and computes no new TEST metric. Values are COPIED from the audited records; DERIVED_DESCRIPTIVE quantities are
arithmetic re-expressions of copied values (seed range, error counts in videos, pair-equivalents, rank positions,
interval overlap), each with its formula. No hypothesis test is performed (owner ruling R6).
"""
import csv
import hashlib
import json
import statistics
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M11 = ROOT / "outputs/audit/M11_TEST"
OUT = ROOT / "outputs/audit/M12_ANALYSIS"
CLOSURE = M11 / "M11_TEST_EVALUATION_CLOSURE.json"
M10 = ROOT / "outputs/audit/M10_TRAIN_VAL_MATRIX_CLOSURE.json"
SPLIT = ROOT / "outputs/audit/M3_SPLIT_COUNTS.csv"
CLOSURE_COMMIT = "01b2b982103fa1e59c6ca48b62ba8eee1f283aa0"
BACKUP_COMMIT = "0c6df42fb54a850f4399ac7c92bf59f6a5d03698"
TRACK_A = ["E01", "E02", "E03", "E04", "E05", "E06c"]
GROUPS = ["E00", *TRACK_A, "E06b"]
SEEDS = [42, 1337, 2026]
DATASETS = ["casia_fasd", "msu_mfsd", "siwmv2"]
VIDEO_METRICS = ["ACER", "APCER", "BPCER", "EER", "AUC", "accuracy", "balanced_accuracy", "F1_spoof",
                 "TPR@FPR=1%", "TPR@FPR=5%"]
LOWER_IS_BETTER = {"ACER", "APCER", "BPCER", "EER"}
FRAME_METRICS = ["ACER", "APCER", "BPCER", "EER", "AUC", "accuracy", "balanced_accuracy", "F1_spoof"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows(name):
    return list(csv.DictReader(open(M11 / "report" / name, newline="")))


def f4(x):
    return "N/A" if x is None else f"{x:.4f}"


def ms(vals):
    return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)


def main():
    closure = json.loads(CLOSURE.read_text())
    inputs = {}
    # --- input integrity against the closure -------------------------------------------------------------
    for name, h in closure["report"]["outputs_sha256"].items():
        if name.endswith(".csv"):
            p = M11 / "report" / name
            assert sha(p) == h, f"report table changed: {name}"
            inputs[str(p.relative_to(ROOT))] = h
    runs_idx = {(r["group"], r["seed"]): r for r in closure["runs"]}
    assert len(runs_idx) == 24
    ev = {}
    for (g, s), r in runs_idx.items():
        p = M11 / "runs" / f"{g}_seed{s}" / "evaluation.json"
        assert sha(p) == r["evaluation_sha256"], f"evaluation changed: {g}/{s}"
        ev[(g, s)] = json.loads(p.read_text())
        inputs[str(p.relative_to(ROOT))] = r["evaluation_sha256"]
    for p in (CLOSURE, M10, SPLIT):
        inputs[str(p.relative_to(ROOT))] = sha(p)
    assert closure["status"] == "M11_PREVIOUS_WORK_TEST_EVALUATION_COMPLETED_AND_AUDITED"
    assert all(closure["gates"].values()) and closure["audits"]["runs_only"] == "PASS" \
        and closure["audits"]["full_with_report"] == "PASS"
    m10 = json.loads(M10.read_text())
    m10_runs = {(r["group"], r["seed"]): r for r in m10["runs"]}

    # --- population -------------------------------------------------------------------------------------
    e0 = ev[("E00", 42)]
    pop = {"videos": 379, "frames": e0["validation"]["frames"], "by_dataset": e0["population"]["counts"],
           "live_videos": e0["video_level"]["counts"]["n_live"], "spoof_videos": e0["video_level"]["counts"]["n_spoof"],
           "live_frames": e0["frame_level"]["counts"]["n_live"], "spoof_frames": e0["frame_level"]["counts"]["n_spoof"],
           "attack_macro_spoof_videos": {r["attack_macro"]: r["denominator"] for r in e0["attack_macro_apcer"]["rows"]},
           "siwmv2_raw_type_spoof_videos": {r["attack_raw"]: r["denominator"]
                                            for r in e0["siwmv2_raw_type_apcer"]["rows"]},
           "bootstrap_clusters": closure_boot_clusters(),
           "identical_population_all_runs": all(
               ev[k]["population"]["counts"] == e0["population"]["counts"] for k in ev)}
    pop["one_video_error_moves"] = {
        "APCER": 1 / pop["spoof_videos"], "BPCER": 1 / pop["live_videos"],
        "ACER_via_one_spoof_video": 1 / (2 * pop["spoof_videos"]), "ACER_via_one_live_video": 1 / (2 * pop["live_videos"]),
        "AUC_per_discordant_pair": 1 / (pop["spoof_videos"] * pop["live_videos"]),
        "formula": "1/n_spoof, 1/n_live, 1/(2 n_spoof), 1/(2 n_live), 1/(n_live n_spoof)"}
    split_rows = list(csv.DictReader(open(SPLIT, newline="")))

    # --- per-run (copied exact values + derived counts) --------------------------------------------------
    npairs = pop["live_videos"] * pop["spoof_videos"]
    per_run = []
    for g in GROUPS:
        for s in SEEDS:
            e, c, v = ev[(g, s)], runs_idx[(g, s)], m10_runs[(g, s)]
            vl = e["video_level"]
            auc = Fraction(vl["AUC"]["exact"])
            row = {"group": g, "seed": s, "track_id": c["track_id"], "selected_epoch": c["selected_epoch"],
                   "frozen_val_threshold_hex": c["frozen_val_threshold_hex"], "run_id": c["run_id"],
                   "checkpoint_file_sha256": c["checkpoint_file_sha256"], "scores_sha256": c["scores_sha256"],
                   "video": {m: {"value": vl[m]["float"], "exact": vl[m]["exact"], "kind": "COPIED"} for m in VIDEO_METRICS},
                   "video_counts": {**vl["counts"], "errors_total": vl["counts"]["live_pred_spoof"] + vl["counts"]["spoof_pred_live"],
                                    "kind": "COPIED (errors_total DERIVED = sum)"},
                   "video_auc_discordant_pair_equivalents": {
                       "value": float((1 - auc) * npairs), "kind": "DERIVED_DESCRIPTIVE",
                       "formula": "(1 - AUC_exact) * n_live * n_spoof (ties count 1/2)"},
                   "frame": {m: {"value": e["frame_level"][m]["float"], "exact": e["frame_level"][m]["exact"]}
                             for m in FRAME_METRICS},
                   "frame_counts": e["frame_level"]["counts"],
                   "dataset_wise": {d: {**{m: e["dataset_wise"][d][m]["float"] for m in
                                           ("ACER", "APCER", "BPCER", "AUC", "accuracy", "balanced_accuracy")},
                                        "spoof_errors": round(e["dataset_wise"][d]["APCER"]["float"] * e["dataset_wise"][d]["counts"]["spoof_videos"]),
                                        "live_errors": round(e["dataset_wise"][d]["BPCER"]["float"] * e["dataset_wise"][d]["counts"]["live_videos"]),
                                        "status": e["dataset_wise"][d]["status"]} for d in DATASETS},
                   "attack_macro_apcer": {r["attack_macro"]: {"numerator": r["numerator"], "denominator": r["denominator"],
                                                               "value": r["APCER"]["float"]}
                                          for r in e["attack_macro_apcer"]["rows"]},
                   "siwmv2_raw_type_apcer": {r["attack_raw"]: {"numerator": r["numerator"], "denominator": r["denominator"],
                                                                "value": r["APCER"]["float"]}
                                             for r in e["siwmv2_raw_type_apcer"]["rows"]},
                   "val": {"acer": v["val_acer_float"], "acer_exact": v["val_acer"], "auc": v["val_auc_float"],
                           "auc_exact": v["val_auc"], "kind": "COPIED from M10 closure (VAL, not TEST)"}}
            per_run.append(row)
    pr = {(r["group"], r["seed"]): r for r in per_run}

    # --- CIs (copied) -------------------------------------------------------------------------------------
    ci = {}
    for r in rows("T06e_bootstrap_ci_per_seed.csv"):
        ci[(r["method_id"], int(r["seed"]), r["metric"])] = {
            "point": float(r["point_estimate"]), "lower": float(r["ci95_lower"]), "upper": float(r["ci95_upper"]),
            "status": r["status"], "valid_replicates": int(r["valid_replicates"])}
    for row in per_run:
        row["bootstrap_ci95"] = {m: ci[(row["group"], row["seed"], m)] for m in ("ACER", "AUC")}

    # --- group summaries (copied means/sd from the qualified tables; cross-checked) ------------------------
    t06 = {r["method_id"]: r for r in rows("T06_downstream_resnet18_video_primary.csv")
           + rows("T06b_downstream_resnet18_video_E06b_native_secondary.csv")}
    t06s = {r["method_id"]: r for r in rows("T06c_downstream_resnet18_video_secondary_metrics_primary.csv")
            + rows("T06d_downstream_resnet18_video_secondary_metrics_E06b.csv")}
    t08 = {r["method_id"]: r for r in rows("T08_downstream_frame.csv")}
    t14 = {(r["method_id"], r["dataset"]): r for r in rows("T14_datasetwise_metrics.csv")}
    t13 = {(r["method_id"], r["attack_macro"]): r for r in rows("T13_attackwise_apcer_macro.csv")}
    t13b = {(r["method_id"], r["attack_raw"]): r for r in rows("T13b_attackwise_apcer_siwmv2_raw14.csv")}
    groups = {}
    for g in GROUPS:
        src = {**t06[g], **t06s[g]}
        gs = {"track_id": t06[g]["track_id"], "method_name": t06[g]["method_name"], "video": {}, "frame": {},
              "dataset_wise": {}, "attack_macro_apcer": {}, "siwmv2_raw_type_apcer": {}}
        for m in VIDEO_METRICS:
            vals = [pr[(g, s)]["video"][m]["value"] for s in SEEDS]
            mean, sd = float(src[f"{m}_mean"]), float(src[f"{m}_sd"])
            rm, rsd = ms(vals)
            assert abs(rm - mean) < 1e-12 and abs(rsd - sd) < 1e-12, (g, m)
            gs["video"][m] = {"mean": mean, "sd_sample": sd, "seeds": dict(zip(map(str, SEEDS), vals)),
                              "min": min(vals), "max": max(vals), "range": max(vals) - min(vals),
                              "kind": "mean/sd COPIED (T06/T06b/T06c/T06d, re-checked against per-run records); "
                                      "min/max/range DERIVED_DESCRIPTIVE"}
        errs = [pr[(g, s)]["video_counts"]["errors_total"] for s in SEEDS]
        gs["video_errors"] = {
            "spoof_pred_live": {str(s): pr[(g, s)]["video_counts"]["spoof_pred_live"] for s in SEEDS},
            "live_pred_spoof": {str(s): pr[(g, s)]["video_counts"]["live_pred_spoof"] for s in SEEDS},
            "total": dict(zip(map(str, SEEDS), errs)), "total_mean": statistics.mean(errs),
            "kind": "COPIED counts; total and mean DERIVED_DESCRIPTIVE (of 379 videos)"}
        dpe = [pr[(g, s)]["video_auc_discordant_pair_equivalents"]["value"] for s in SEEDS]
        gs["auc_discordant_pair_equivalents"] = {"seeds": dict(zip(map(str, SEEDS), dpe)), "mean": statistics.mean(dpe),
                                                 "of_pairs": npairs, "kind": "DERIVED_DESCRIPTIVE"}
        for m in FRAME_METRICS:
            gs["frame"][m] = {"mean": float(t08[g][f"{m}_mean"]), "sd_sample": float(t08[g][f"{m}_sd"]),
                              "kind": "COPIED (T08; non-primary diagnostic, R4)"}
        for d in DATASETS:
            r = t14[(g, d)]
            gs["dataset_wise"][d] = {m: {"mean": float(r[f"{m}_mean"]), "sd_sample": float(r[f"{m}_sd"])}
                                     for m in ("ACER", "AUC", "APCER", "BPCER")}
            gs["dataset_wise"][d]["errors_by_seed"] = {
                str(s): {"spoof": pr[(g, s)]["dataset_wise"][d]["spoof_errors"],
                         "live": pr[(g, s)]["dataset_wise"][d]["live_errors"]} for s in SEEDS}
        for a in pop["attack_macro_spoof_videos"]:
            r = t13[(g, a)]
            gs["attack_macro_apcer"][a] = {"mean": float(r["APCER_mean"]), "sd_sample": float(r["APCER_sd"]),
                                           "misses_by_seed": {str(s): pr[(g, s)]["attack_macro_apcer"][a]["numerator"]
                                                              for s in SEEDS},
                                           "denominator": pop["attack_macro_spoof_videos"][a]}
        for a in pop["siwmv2_raw_type_spoof_videos"]:
            r = t13b[(g, a)]
            gs["siwmv2_raw_type_apcer"][a] = {"mean": float(r["APCER_mean"]), "sd_sample": float(r["APCER_sd"]),
                                              "status_by_seed": r["table_status_by_seed"],
                                              "misses_by_seed": {str(s): pr[(g, s)]["siwmv2_raw_type_apcer"][a]["numerator"]
                                                                 for s in SEEDS},
                                              "denominator": pop["siwmv2_raw_type_spoof_videos"][a]}
        vacc = [pr[(g, s)]["val"]["acer"] for s in SEEDS]
        vauc = [pr[(g, s)]["val"]["auc"] for s in SEEDS]
        gs["val_vs_test"] = {"val_acer_mean": statistics.mean(vacc), "val_auc_mean": statistics.mean(vauc),
                             "test_acer_mean": gs["video"]["ACER"]["mean"], "test_auc_mean": gs["video"]["AUC"]["mean"],
                             "val_runs_with_acer_zero": sum(1 for x in vacc if x == 0.0),
                             "kind": "VAL COPIED from M10 closure; difference is descriptive only"}
        gs["ci95_per_seed"] = {m: {str(s): ci[(g, s, m)] for s in SEEDS} for m in ("ACER", "AUC")}
        groups[g] = gs

    # --- descriptive comparisons (track A only; E00 reference; E06b separate) -----------------------------
    def rank(metric, members):
        key = lambda g: groups[g]["video"][metric]["mean"]
        order = sorted(members, key=key, reverse=metric not in LOWER_IS_BETTER)
        return order
    ranks = {m: rank(m, TRACK_A) for m in VIDEO_METRICS}
    rank_by_seed = {m: {str(s): sorted(TRACK_A, key=lambda g: pr[(g, s)]["video"][m]["value"],
                                       reverse=m not in LOWER_IS_BETTER) for s in SEEDS} for m in ("ACER", "AUC")}
    reversals = []
    for i, a in enumerate(TRACK_A):
        for b in TRACK_A[i + 1:]:
            da = groups[a]["video"]["ACER"]["mean"] - groups[b]["video"]["ACER"]["mean"]
            du = groups[a]["video"]["AUC"]["mean"] - groups[b]["video"]["AUC"]["mean"]
            if da != 0 and du != 0 and (da < 0) == (du < 0):   # lower ACER together with lower AUC
                lo = a if da < 0 else b
                hi = b if lo == a else a
                reversals.append({"lower_acer_and_lower_auc": lo, "other": hi,
                                  "acer_means": [groups[lo]["video"]["ACER"]["mean"], groups[hi]["video"]["ACER"]["mean"]],
                                  "auc_means": [groups[lo]["video"]["AUC"]["mean"], groups[hi]["video"]["AUC"]["mean"]]})
    overlap = {}
    for m in ("ACER", "AUC"):
        for s in SEEDS:
            ivs = [(ci[(g, s, m)]["lower"], ci[(g, s, m)]["upper"]) for g in TRACK_A + ["E00"]]
            overlap[f"{m}|{s}"] = {"common_intersection_nonempty": max(l for l, _ in ivs) <= min(u for _, u in ivs),
                                   "max_lower": max(l for l, _ in ivs), "min_upper": min(u for _, u in ivs),
                                   "members": TRACK_A + ["E00"]}
    vs_e00 = {g: {"acer_mean_minus_e00": groups[g]["video"]["ACER"]["mean"] - groups["E00"]["video"]["ACER"]["mean"],
                  "auc_mean_minus_e00": groups[g]["video"]["AUC"]["mean"] - groups["E00"]["video"]["AUC"]["mean"],
                  "mean_errors_minus_e00": groups[g]["video_errors"]["total_mean"] - groups["E00"]["video_errors"]["total_mean"],
                  "seeds_with_lower_acer_than_e00_same_seed": sum(
                      1 for s in SEEDS if pr[(g, s)]["video"]["ACER"]["value"] < pr[("E00", s)]["video"]["ACER"]["value"])}
              for g in TRACK_A}
    a_acer = [groups[g]["video"]["ACER"]["mean"] for g in TRACK_A]
    seed_ranges = {g: groups[g]["video"]["ACER"]["range"] for g in GROUPS}
    descriptive = {
        "kind": "DERIVED_DESCRIPTIVE; no hypothesis test; ranks are of point estimates only",
        "track_a_rank_by_mean": ranks, "track_a_rank_by_seed": rank_by_seed,
        "acer_auc_rank_reversal_pairs": reversals, "ci95_common_intersection": overlap, "vs_E00_reference": vs_e00,
        "track_a_acer_mean_spread": {"min": min(a_acer), "max": max(a_acer), "spread": max(a_acer) - min(a_acer),
                                     "spread_in_videos_equiv": {"live_videos": (max(a_acer) - min(a_acer)) * 2 * pop["live_videos"],
                                                                "spoof_videos": (max(a_acer) - min(a_acer)) * 2 * pop["spoof_videos"]}},
        "acer_seed_range_by_group": seed_ranges,
        "val_acer_zero_runs_total": sum(groups[g]["val_vs_test"]["val_runs_with_acer_zero"] for g in GROUPS),
        "e06b_vs_e06c": {"note": "DESCRIPTIVE_CROSS_TRACK_DIAGNOSTIC_ONLY (R5); not a controlled comparison",
                         "acer_mean": [groups["E06b"]["video"]["ACER"]["mean"], groups["E06c"]["video"]["ACER"]["mean"]],
                         "auc_mean": [groups["E06b"]["video"]["AUC"]["mean"], groups["E06c"]["video"]["AUC"]["mean"]]}}

    manifest = {
        "record": "M12_PREVIOUS_WORK_RESULT_SUMMARY_MANIFEST", "schema": "m12_result_summary_v1",
        "scope": "read-only re-expression of the audited M11 previous-work TEST evaluation; no inference, no new TEST "
                 "metric, no hypothesis test; per-video TEST scores deliberately not read (see TEST-contamination "
                 "assessment)",
        "identity": {"m11_closure_commit": CLOSURE_COMMIT, "m11_backup_commit": BACKUP_COMMIT,
                     "m11_closure_sha256": sha(CLOSURE), "m11_status": closure["status"],
                     "m11_activation_commit": closure["activation_commit"], "m11_authority": closure["authority"],
                     "evaluator": "ResNet-18 (spec 14), RAW-MATCHED view only (R7)", "inputs_sha256": inputs},
        "disclosures": {**closure["disclosures"], "extra": closure["disclosures_extra"], "rulings": closure["rulings"]},
        "population": pop, "split_counts": split_rows,
        "groups": groups, "runs": per_run, "descriptive": descriptive,
        "not_available": {
            "DINOv3 secondary evaluator (spec 14.2)": "not run for previous work; not authorized",
            "paired bootstrap / Holm (spec 18)": "defined for GPAT-B0 vs baselines; NOT_APPLICABLE to previous work (R6)",
            "E06a / E07a / E07b / E07c": "E06a is realised as E06c (A1 identity-free); DiffFAS family excluded by A9",
            "QUALITY-MATCHED view": "not run (R7 RAW_MATCHED_ONLY_CURRENT_STAGE)"}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "M12_RESULT_SUMMARY_MANIFEST.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    (OUT / "M12_RESULT_TABLES.md").write_text(tables_md(manifest))
    print(json.dumps({"groups": len(groups), "runs": len(per_run), "inputs": len(inputs)}))


def closure_boot_clusters():
    rs = rows("T06e_bootstrap_ci_per_seed.csv")
    return {"clusters_per_dataset": rs[0]["clusters_per_dataset"], "videos_per_dataset": rs[0]["videos_per_dataset"],
            "units": rs[0]["units"], "n_resamples": int(rs[0]["n_resamples"])}


def tables_md(m):
    g = m["groups"]
    p = m["population"]
    L = ["# M12 result tables (generated from the audited M11 records)", "",
         "Generated by `tools/m12_previous_work_analysis.py` from the committed M11 evidence. It is RAW-MATCHED only, "
         "uses the ResNet-18 evaluator, gives video-level results unless marked, and reports mean ± sample SD over "
         "seeds 42/1337/2026. Track A (A_FAIR_COMMON_IDENTITY_FREE) is the primary comparison. E00 is the real-only "
         "reference. E06b (B_NATIVE_FULL_SECONDARY) is shown separately and is never ranked with track A.", "",
         f"TEST population: {p['videos']} videos ({p['live_videos']} live / {p['spoof_videos']} spoof) and "
         f"{p['frames']} frames. One spoof-video error changes APCER by {f4(p['one_video_error_moves']['APCER'])}; "
         f"one live-video error changes BPCER by {f4(p['one_video_error_moves']['BPCER'])}.", "",
         "## Table M12-1. Primary video-level metrics", "",
         "| Method | Track | ACER | APCER | BPCER | EER | AUC | Errors / 379 (by seed 42/1337/2026) |",
         "|---|---|---|---|---|---|---|---|"]

    def cell(gr, met, sec="video"):
        x = g[gr][sec][met]
        return f"{f4(x['mean'])} ± {f4(x['sd_sample'])}"
    for gr in GROUPS:
        e = g[gr]["video_errors"]["total"]
        L.append(f"| {gr} | {g[gr]['track_id']} | " + " | ".join(cell(gr, k) for k in ("ACER", "APCER", "BPCER", "EER", "AUC"))
                 + f" | {e['42']}/{e['1337']}/{e['2026']} |")
    L += ["", "## Table M12-2. Secondary video-level metrics", "",
          "| Method | Accuracy | Balanced acc. | Spoof F1 | TPR@FPR=1% | TPR@FPR=5% |", "|---|---|---|---|---|---|"]
    for gr in GROUPS:
        L.append(f"| {gr} | " + " | ".join(cell(gr, k) for k in ("accuracy", "balanced_accuracy", "F1_spoof",
                                                                   "TPR@FPR=1%", "TPR@FPR=5%")) + " |")
    L += ["", "## Table M12-3. Per-seed ACER and AUC with 95% cluster-bootstrap CIs (per seed, never pooled)", "",
          "| Method | Seed | ACER [95% CI] | AUC [95% CI] | Spoof→live / live→spoof errors | VAL ACER (M10) |",
          "|---|---|---|---|---|---|"]
    for r in m["runs"]:
        a, u = r["bootstrap_ci95"]["ACER"], r["bootstrap_ci95"]["AUC"]
        L.append(f"| {r['group']} | {r['seed']} | {f4(a['point'])} [{f4(a['lower'])}, {f4(a['upper'])}] | "
                 f"{f4(u['point'])} [{f4(u['lower'])}, {f4(u['upper'])}] | {r['video_counts']['spoof_pred_live']} / "
                 f"{r['video_counts']['live_pred_spoof']} | {f4(r['val']['acer'])} |")
    L += ["", "## Table M12-4. Dataset-wise ACER and AUC", "",
          "| Method | CASIA-FASD ACER | CASIA AUC | MSU-MFSD ACER | MSU AUC | SiW-Mv2 ACER | SiW-Mv2 AUC |",
          "|---|---|---|---|---|---|---|"]
    for gr in GROUPS:
        dw = g[gr]["dataset_wise"]
        L.append(f"| {gr} | " + " | ".join(f"{f4(dw[d][k]['mean'])} ± {f4(dw[d][k]['sd_sample'])}"
                                            for d in DATASETS for k in ("ACER", "AUC")) + " |")
    n = p["by_dataset"]
    L += ["", "Dataset TEST sizes (live/spoof videos): " + "; ".join(
        f"{d} {n[d]['live_videos']}/{n[d]['spoof_videos']}" for d in DATASETS) + ".", "",
          "## Table M12-5. Attack-macro APCER (missed spoof videos summed over the 3 seeds / 3 × denominator)", "",
          "| Method | " + " | ".join(f"{a} (n={p['attack_macro_spoof_videos'][a]})" for a in p["attack_macro_spoof_videos"]) + " |",
          "|---|" + "---|" * len(p["attack_macro_spoof_videos"])]
    for gr in GROUPS:
        am = g[gr]["attack_macro_apcer"]
        L.append(f"| {gr} | " + " | ".join(
            f"{f4(am[a]['mean'])} ({sum(am[a]['misses_by_seed'].values())}/{3 * am[a]['denominator']})" for a in am) + " |")
    L += ["", "## Table M12-6. SiW-Mv2 raw 14-type APCER (mean over seeds; missed/3×n)", "",
          "| Type (n) | " + " | ".join(GROUPS) + " |", "|---|" + "---|" * len(GROUPS)]
    for a, nn in p["siwmv2_raw_type_spoof_videos"].items():
        L.append(f"| {a} ({nn}) | " + " | ".join(
            f"{f4(g[gr]['siwmv2_raw_type_apcer'][a]['mean'])} ({sum(g[gr]['siwmv2_raw_type_apcer'][a]['misses_by_seed'].values())}/{3 * nn})"
            for gr in GROUPS) + " |")
    L += ["", "## Table M12-7. Frame-level diagnostics (non-primary, R4; frames are correlated within videos)", "",
          "| Method | ACER | APCER | BPCER | EER | AUC |", "|---|---|---|---|---|---|"]
    for gr in GROUPS:
        L.append(f"| {gr} | " + " | ".join(cell(gr, k, "frame") for k in ("ACER", "APCER", "BPCER", "EER", "AUC")) + " |")
    d = m["descriptive"]
    L += ["", "## Table M12-8. Descriptive comparison with the real-only reference E00 (no test)", "",
          "| Method | ΔACER mean vs E00 | ΔAUC mean vs E00 | Δ mean errors (videos) | Seeds with ACER < E00 (same seed) |",
          "|---|---|---|---|---|"]
    for gr, x in d["vs_E00_reference"].items():
        L.append(f"| {gr} | {x['acer_mean_minus_e00']:+.4f} | {x['auc_mean_minus_e00']:+.4f} | "
                 f"{x['mean_errors_minus_e00']:+.2f} | {x['seeds_with_lower_acer_than_e00_same_seed']}/3 |")
    L += ["", "## Table M12-9. VAL (selection split) vs TEST, group means", "",
          "| Method | VAL ACER | TEST ACER | VAL AUC | TEST AUC | Seeds with VAL ACER = 0 |", "|---|---|---|---|---|---|"]
    for gr in GROUPS:
        v = g[gr]["val_vs_test"]
        L.append(f"| {gr} | {f4(v['val_acer_mean'])} | {f4(v['test_acer_mean'])} | {f4(v['val_auc_mean'])} | "
                 f"{f4(v['test_auc_mean'])} | {v['val_runs_with_acer_zero']}/3 |")
    L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    main()
