"""M11 previous-work TEST reporting: seed aggregation and result tables (pure, stdlib only).

Input: one evaluation per frozen detector (m11_evaluation.evaluate output plus its run provenance). Rules:
  - the result set must be exactly the 24 frozen (group, seed) runs of the M11 input inventory, each carrying the
    inventory's track label, checkpoint SHA256 and frozen threshold (any mismatch refuses: no substitution, no
    re-selection, no best-seed choice -- there is no min/max-over-seeds function here);
  - every reported mean is over the three detector seeds with the SAMPLE standard deviation (n - 1) (spec 0, 18;
    metrics.seed_mean_std). If a metric is N/A in any seed the aggregate is N/A with the reason (no averaging over a
    subset of seeds);
  - track separation (O7): the primary table holds E00 (real-only lower bound) and the A_FAIR_COMMON_IDENTITY_FREE
    methods; E06b (B_NATIVE_FULL_SECONDARY) is written only to its own secondary table and is never ranked or pooled
    with track A. Every row carries track_id;
  - RAW-MATCHED is the only view in this stage (O6, owner ruling R7);
  - spec 18 / owner ruling R2: each detector seed carries its own cluster-bootstrap 95% percentile CI of video ACER and
    AUC (m11_bootstrap); CIs are reported per seed (T06 columns ci95_<metric>_seed<S>, full detail in T06e) and never
    pooled across seeds; seed variability (mean +/- sample SD) and cluster-resampling uncertainty are reported
    separately;
  - R4: frame-level AUC/EER are non-primary diagnostics in T08 (correlated observations);
  - R5: E06b vs E06c appears only in the descriptive appendix A01 (per-seed values and differences; no test, no
    pooling, no causal reading); R6: no significance statistics anywhere.
"""
from __future__ import annotations

import csv
import io
from fractions import Fraction
from typing import Sequence

from . import metrics as M
from . import m11_evaluation as E

PRIMARY_TRACKS = ("binary", "A_FAIR_COMMON_IDENTITY_FREE")
SECONDARY_TRACK = "B_NATIVE_FULL_SECONDARY"
SEEDS = (42, 1337, 2026)
VIEW = "RAW_MATCHED"
CROSS_TRACK_CAVEAT = ("DESCRIPTIVE_CROSS_TRACK_DIAGNOSTIC_ONLY (owner ruling R5): E06b is B_NATIVE_FULL_SECONDARY "
                      "(native, type-supervised DSDG), E06c is A_FAIR_COMMON_IDENTITY_FREE (binary identity-free DSDG); "
                      "the methods differ in more than one factor, so the difference is not a controlled estimate of "
                      "binary vs native training; no significance test; not part of any primary comparison")


class ReportingError(ValueError):
    pass


def _f(v):
    return None if v is None else float(v)


def check_result_set(results: Sequence[dict], inventory_runs: Sequence[dict]) -> None:
    """results: [{group, seed, track_id, checkpoint_file_sha256, threshold_hex, evaluation}] -- must equal the frozen
    inventory one-to-one."""
    inv = {(r["group"], r["detector_seed"]): r for r in inventory_runs}
    keys = [(r["group"], r["seed"]) for r in results]
    if len(keys) != len(set(keys)):
        raise ReportingError("duplicate (group, seed) evaluation: only one evaluation per frozen detector is allowed")
    if set(keys) != set(inv):
        raise ReportingError(f"result set differs from the frozen inventory: missing {sorted(set(inv) - set(keys))}, "
                             f"extra {sorted(set(keys) - set(inv))}")
    for r in results:
        i = inv[(r["group"], r["seed"])]
        if r["track_id"] != i["track_id"]:
            raise ReportingError(f"{r['group']} seed {r['seed']}: track {r['track_id']} != frozen {i['track_id']}")
        if r["checkpoint_file_sha256"] != i["checkpoint_file_sha256"]:
            raise ReportingError(f"{r['group']} seed {r['seed']}: checkpoint is not the frozen selected checkpoint")
        if r["threshold_hex"] != i["frozen_val_threshold_hex"] or r["evaluation"]["threshold_hex"] != i["frozen_val_threshold_hex"]:
            raise ReportingError(f"{r['group']} seed {r['seed']}: threshold is not the frozen VAL threshold")
        if r["evaluation"]["status"] != E.STATUS_COMPLETE:
            raise ReportingError(f"{r['group']} seed {r['seed']}: evaluation is {r['evaluation']['status']} "
                                 f"{r['evaluation']['fail_closed']} -- mandatory metrics failed closed")
        bs = r.get("bootstrap")
        if not bs or bs["group"] != r["group"] or bs["seed"] != r["seed"] \
                or bs["threshold_hex"] != i["frozen_val_threshold_hex"] or sorted(bs["metrics"]) != ["ACER", "AUC"]:
            raise ReportingError(f"{r['group']} seed {r['seed']}: the R2 bootstrap result is missing or not bound to "
                                 "this detector")
        for m in ("ACER", "AUC"):
            if bs["metrics"][m]["point_estimate"] != float(r["evaluation"]["video_level"][m]):
                raise ReportingError(f"{r['group']} seed {r['seed']}: bootstrap point estimate of {m} differs from "
                                     "the evaluation")


def seed_stat(values_by_seed: dict) -> dict:
    """{seed: Fraction|float|None} over exactly the three frozen seeds -> mean / sample SD or N/A."""
    if sorted(values_by_seed) != sorted(SEEDS):
        raise ReportingError(f"seed set {sorted(values_by_seed)} != {list(SEEDS)}")
    na = [s for s in SEEDS if values_by_seed[s] is None]
    per = {str(s): _f(values_by_seed[s]) for s in SEEDS}
    if na:
        return {"mean": None, "sample_std": None, "n": 3, "status": "N/A",
                "reason": f"undefined in seed(s) {na}", "per_seed": per}
    st = M.seed_mean_std([float(values_by_seed[s]) for s in SEEDS])
    return {"mean": st["mean"], "sample_std": st["sample_std"], "n": st["n"], "status": "VALID", "reason": None,
            "per_seed": per}


def _by_group(results):
    out = {}
    for r in results:
        out.setdefault(r["group"], {})[r["seed"]] = r
    return out


def aggregate(results: Sequence[dict], inventory_runs: Sequence[dict]) -> dict:
    check_result_set(results, inventory_runs)
    groups = _by_group(results)
    order = [g for g in dict.fromkeys(r["group"] for r in inventory_runs)]
    agg = {}
    for g in order:
        rs = groups[g]
        track = rs[SEEDS[0]]["track_id"]
        ev = {s: rs[s]["evaluation"] for s in SEEDS}
        a = {"track_id": track,
             "video": {k: seed_stat({s: ev[s]["video_level"][k] for s in SEEDS}) for k in E.VIDEO_METRICS},
             "frame": {k: seed_stat({s: ev[s]["frame_level"][k] for s in SEEDS}) for k in E.FRAME_METRICS},
             "dataset": {ds: {k: seed_stat({s: (ev[s]["dataset_wise"][ds].get(k) if ev[s]["dataset_wise"][ds]["status"]
                                               == "VALID" else None) for s in SEEDS}) for k in ("ACER", "AUC", "APCER", "BPCER")}
                         for ds in E.DATASETS},
             "attack_macro": {}, "siw_raw": {}, "siw_raw_status": {str(s): ev[s]["siwmv2_raw_type_apcer"]["status"]
                                                                   for s in SEEDS}}
        for row in ev[SEEDS[0]]["attack_macro_apcer"]["rows"]:
            m = row["attack_macro"]
            vals = {s: next(x for x in ev[s]["attack_macro_apcer"]["rows"] if x["attack_macro"] == m)["APCER"] for s in SEEDS}
            a["attack_macro"][m] = seed_stat(vals)
        for row in ev[SEEDS[0]]["siwmv2_raw_type_apcer"]["rows"]:
            t = row["attack_raw"]
            vals = {s: next(x for x in ev[s]["siwmv2_raw_type_apcer"]["rows"] if x["attack_raw"] == t)["APCER"] for s in SEEDS}
            a["siw_raw"][t] = seed_stat(vals)
        agg[g] = a
    return agg


def _ci_cell(x: dict) -> str:
    if x["status"] != "VALID":
        return f"N/A ({x['reason']})"
    return f"[{x['lower']:.4f}, {x['upper']:.4f}]"


def _fmt(st: dict) -> str:
    if st["status"] != "VALID":
        return f"N/A ({st['reason']})"
    return f"{st['mean']:.4f} ± {st['sample_std']:.4f}"


def to_csv(rows: list[dict], columns: list[str]) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in columns})
    return buf.getvalue().encode("utf-8")


def _assert_tracks(rows: list[dict], allowed: tuple) -> list[dict]:
    bad = sorted({r["track_id"] for r in rows} - set(allowed))
    if bad:
        raise ReportingError(f"table for tracks {allowed} would contain {bad}: tracks are never pooled")
    return rows


def _stat_cols(prefix: str, st: dict) -> dict:
    return {f"{prefix}_mean": st["mean"], f"{prefix}_sd": st["sample_std"], f"{prefix}_display": _fmt(st),
            **{f"{prefix}_seed{s}": st["per_seed"][str(s)] for s in SEEDS}}


def build_tables(results: Sequence[dict], inventory_runs: Sequence[dict], *, label: str) -> dict[str, bytes]:
    """{filename: csv bytes}. `label` is written in every row (e.g. SCIENTIFIC_TEST or SYNTHETIC_FIXTURE)."""
    agg = aggregate(results, inventory_runs)
    bsr = {(r["group"], r["seed"]): r["bootstrap"] for r in results}
    names = {r["group"]: r.get("method_name", r["group"]) for r in inventory_runs}
    main_cols = ["ACER", "AUC", "EER", "APCER", "BPCER"]
    sec_cols = ["accuracy", "balanced_accuracy", "F1_spoof", "TPR@FPR=1%", "TPR@FPR=5%"]

    def video_rows(tracks, cols, ci):
        rows = []
        for g, a in agg.items():
            if a["track_id"] not in tracks:
                continue
            row = {"method_id": g, "method_name": names[g], "track_id": a["track_id"], "evaluator_id": "resnet18",
                   "view": VIEW, "n_seeds": 3, "label": label}
            for k in cols:
                row.update(_stat_cols(k, a["video"][k]))
            if ci:
                for m in ("ACER", "AUC"):
                    for s_ in SEEDS:
                        row[f"ci95_{m}_seed{s_}"] = _ci_cell(bsr[(g, s_)]["metrics"][m])
            rows.append(row)
        return _assert_tracks(rows, tracks)

    def cols_for(cols, ci):
        base = ["method_id", "method_name", "track_id", "evaluator_id", "view", "n_seeds"]
        stat = [c for k in cols for c in (f"{k}_mean", f"{k}_sd", f"{k}_display") + tuple(f"{k}_seed{s}" for s in SEEDS)]
        return base + stat + ([f"ci95_{m}_seed{s_}" for m in ("ACER", "AUC") for s_ in SEEDS] if ci else []) + ["label"]

    out = {
        "T06_downstream_resnet18_video_primary.csv": to_csv(video_rows(PRIMARY_TRACKS, main_cols, True),
                                                            cols_for(main_cols, True)),
        "T06b_downstream_resnet18_video_E06b_native_secondary.csv": to_csv(
            video_rows((SECONDARY_TRACK,), main_cols, True), cols_for(main_cols, True)),
        "T06c_downstream_resnet18_video_secondary_metrics_primary.csv": to_csv(
            video_rows(PRIMARY_TRACKS, sec_cols, False), cols_for(sec_cols, False)),
        "T06d_downstream_resnet18_video_secondary_metrics_E06b.csv": to_csv(
            video_rows((SECONDARY_TRACK,), sec_cols, False), cols_for(sec_cols, False)),
    }
    # T08 frame-level diagnostics (D9 video threshold)
    rows = []
    for g, a in agg.items():
        row = {"method_id": g, "track_id": a["track_id"], "threshold_source": "frozen VAL video threshold (D9)",
               "note": E.FRAME_NOTE, "label": label}
        for k in E.FRAME_METRICS:
            row.update(_stat_cols(k, a["frame"][k]))
        rows.append(row)
    fcols = ["method_id", "track_id", "threshold_source"] + [c for k in E.FRAME_METRICS for c in
                                                            (f"{k}_mean", f"{k}_sd", f"{k}_display") +
                                                            tuple(f"{k}_seed{s}" for s in SEEDS)] + ["note", "label"]
    out["T08_downstream_frame.csv"] = to_csv(rows, fcols)
    # T13 attack-wise
    rows, rows_raw = [], []
    for g, a in agg.items():
        for m, st in a["attack_macro"].items():
            rows.append({"method_id": g, "track_id": a["track_id"], "attack_macro": m, **_stat_cols("APCER", st),
                         "label": label})
        for t, st in a["siw_raw"].items():
            rows_raw.append({"method_id": g, "track_id": a["track_id"], "attack_raw": t,
                             "table_status_by_seed": ";".join(f"{s}:{a['siw_raw_status'][str(s)]}" for s in SEEDS),
                             **_stat_cols("APCER", st), "label": label})
    scols = ["APCER_mean", "APCER_sd", "APCER_display"] + [f"APCER_seed{s}" for s in SEEDS]
    out["T13_attackwise_apcer_macro.csv"] = to_csv(rows, ["method_id", "track_id", "attack_macro"] + scols + ["label"])
    out["T13b_attackwise_apcer_siwmv2_raw14.csv"] = to_csv(
        rows_raw, ["method_id", "track_id", "attack_raw", "table_status_by_seed"] + scols + ["label"])
    # T14 dataset-wise
    rows = []
    for g, a in agg.items():
        for ds in E.DATASETS:
            row = {"method_id": g, "track_id": a["track_id"], "dataset": ds, "label": label,
                   "grouping_note": "SiW-Mv2 units are canonical-video content groups, not subjects (owner Q-14)"
                   if ds == "siwmv2" else "subject-disjoint split"}
            for k in ("ACER", "AUC", "APCER", "BPCER"):
                row.update(_stat_cols(k, a["dataset"][ds][k]))
            rows.append(row)
    dcols = ["method_id", "track_id", "dataset"] + [c for k in ("ACER", "AUC", "APCER", "BPCER") for c in
                                                   (f"{k}_mean", f"{k}_sd", f"{k}_display") +
                                                   tuple(f"{k}_seed{s}" for s in SEEDS)] + ["grouping_note", "label"]
    out["T14_datasetwise_metrics.csv"] = to_csv(rows, dcols)
    # per-run long table (exact rationals) and curve points for the figures
    rows, curves = [], []
    for r in sorted(results, key=lambda x: ([i["group"] for i in inventory_runs].index(x["group"]), x["seed"])):
        ev = r["evaluation"]
        for k in E.VIDEO_METRICS:
            v = ev["video_level"][k]
            rows.append({"method_id": r["group"], "track_id": r["track_id"], "seed": r["seed"], "level": "video",
                         "metric": k, "value": _f(v), "exact": f"{v.numerator}/{v.denominator}"
                         if isinstance(v, Fraction) else ("N/A" if v is None else repr(v)),
                         "threshold_hex": ev["threshold_hex"], "checkpoint_file_sha256": r["checkpoint_file_sha256"],
                         "label": label})
        for p in ev["curve_points"]:
            curves.append({"method_id": r["group"], "track_id": r["track_id"], "seed": r["seed"],
                           "threshold": repr(p["threshold"]), "APCER": _f(p["APCER"]), "BPCER": _f(p["BPCER"]),
                           "FPR": _f(p["FPR"]), "TPR": _f(p["TPR"]), "label": label})
    out["T06_per_run_video_metrics_exact.csv"] = to_csv(rows, ["method_id", "track_id", "seed", "level", "metric",
                                                               "value", "exact", "threshold_hex",
                                                               "checkpoint_file_sha256", "label"])
    # T06e: R2 per-seed bootstrap CIs with full provenance
    rows = []
    for r in sorted(results, key=lambda x: ([i["group"] for i in inventory_runs].index(x["group"]), x["seed"])):
        bs = r["bootstrap"]
        for m in ("ACER", "AUC"):
            x = bs["metrics"][m]
            rows.append({"method_id": r["group"], "track_id": r["track_id"], "seed": r["seed"], "metric": m,
                         "point_estimate": x["point_estimate"], "point_exact": x["point_exact"],
                         "ci95_lower": x["lower"], "ci95_upper": x["upper"], "status": x["status"],
                         "reason": x["reason"] or "", "ci_type": f"percentile 95% (numpy.quantile method="
                                                                f"{bs['quantile_method']})",
                         "n_resamples": bs["n_resamples"], "valid_replicates": x["valid_replicates"],
                         "undefined_replicates": x["undefined_replicates"],
                         "resampled_videos_min": x["resampled_videos_min_max"][0],
                         "resampled_videos_max": x["resampled_videos_min_max"][1],
                         "units": "; ".join(f"{d}: {u}" for d, u in bs["units"].items()),
                         "clusters_per_dataset": "; ".join(f"{d}={n}" for d, n in bs["clusters_per_dataset"].items()),
                         "videos_per_dataset": "; ".join(f"{d}={n}" for d, n in bs["videos_per_dataset"].items()),
                         "rng_domain": x["rng"]["domain"], "rng_sha256": x["rng"]["sha256"],
                         "numpy_version": bs["numpy_version"], "threshold_hex": bs["threshold_hex"],
                         "scope": "per detector seed; never pooled across seeds", "label": label})
    out["T06e_bootstrap_ci_per_seed.csv"] = to_csv(rows, list(rows[0]) if rows else ["method_id"])
    # A01: R5 descriptive cross-track appendix (E06b vs E06c), only when both are in the frozen inventory
    groups = {r["group"] for r in inventory_runs}
    if {"E06b", "E06c"} <= groups:
        by = {(r["group"], r["seed"]): r for r in results}
        rows = []
        for s_ in SEEDS:
            b_, c_ = by[("E06b", s_)], by[("E06c", s_)]
            for k in E.VIDEO_METRICS:
                vb, vc = b_["evaluation"]["video_level"][k], c_["evaluation"]["video_level"][k]
                d = None if vb is None or vc is None else vb - vc
                rows.append({"seed": s_, "metric": k, "E06b_track": b_["track_id"], "E06b_value": _f(vb),
                             "E06c_track": c_["track_id"], "E06c_value": _f(vc),
                             "difference_E06b_minus_E06c": _f(d),
                             "difference_exact": "N/A" if d is None else (f"{d.numerator}/{d.denominator}"
                                                                          if isinstance(d, Fraction) else repr(d)),
                             "caveat": CROSS_TRACK_CAVEAT, "label": label})
        out["A01_E06b_vs_E06c_descriptive_cross_track.csv"] = to_csv(
            rows, ["seed", "metric", "E06b_track", "E06b_value", "E06c_track", "E06c_value",
                   "difference_E06b_minus_E06c", "difference_exact", "caveat", "label"])
    out["curves_roc_det_points.csv"] = to_csv(curves, ["method_id", "track_id", "seed", "threshold", "APCER", "BPCER",
                                                       "FPR", "TPR", "label"])
    return out
