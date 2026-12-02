"""M11 previous-work TEST evaluator -- metric stage (pure functions, stdlib only; no I/O, no torch).

Every number is computed by the frozen, owner-approved primitives in gpatbench/downstream/metrics.py (spec 15-16,
evaluator contract D4 and D7-D10); this module adds no metric definition. It adds only:
  - strict input validation that refuses (never repairs) bad prediction records: missing keys, duplicate frame or
    sample identities, non-finite or out-of-range probabilities, p_frame != sigmoid(logit), invalid labels, unknown or
    missing dataset identities, label / attack_macro contradictions;
  - completeness against the authoritative population (missing or extra predictions refuse);
  - fail-closed handling of subgroup metadata: if any spoof video lacks a valid attack_macro, the attack-macro table
    is INVALID as a whole and the evaluation status is FAIL_CLOSED_INCOMPLETE (nothing is imputed or fabricated); the
    SiW-Mv2 raw table follows D10 RAW_TYPE_COVERAGE_V1 (whole table N/A RAW_LABEL_COVERAGE_INVALID);
  - exact serialization (rationals as "n/d" plus float).

Frozen rules applied (sources: spec 15-16; configs/amendments/m8_downstream_evaluator_contract.yaml):
  p_frame = sigmoid(logit) = P(spoof) (D3); video score = arithmetic mean of the canonical video's frame
  probabilities, canonical video = (dataset, video_id) (spec 15); decision spoof iff score >= frozen VAL threshold
  (D4); APCER / BPCER / ACER from video counts (spec 16); AUC exact Mann-Whitney, ties 1/2, spoof positive; EER by
  D7 linear interpolation over the section-15 candidates; spoof-class F1 (D8); TPR@FPR=x as max (1 - APCER) over the
  section-15 candidates with BPCER <= x, no interpolation (D8); accuracy and balanced accuracy = 1 - ACER (spec 16);
  dataset-wise ACER/AUC and attack_macro APCER at the same frozen threshold (spec 16); SiW-Mv2 raw 14-type APCER (D10);
  frame-level diagnostics at the frozen VIDEO threshold (D9). The threshold is an input: it is never fitted here.
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Iterable, Sequence

from . import metrics as M

RULE = "SPOOF_IF_SCORE_GE_THRESHOLD"                       # D4
DATASETS = ("casia_fasd", "msu_mfsd", "siwmv2")
FRAME_KEYS = ("sample_id", "dataset", "subject_id_global", "video_id", "frame_index", "y_true", "attack_raw",
              "attack_macro", "p_frame")
TPR_TARGETS = ("0.01", "0.05")
VIDEO_METRICS = ("APCER", "BPCER", "ACER", "AUC", "EER", "accuracy", "balanced_accuracy", "F1_spoof",
                 "TPR@FPR=1%", "TPR@FPR=5%")
FRAME_METRICS = ("APCER", "BPCER", "ACER", "accuracy", "balanced_accuracy", "F1_spoof", "AUC", "EER")
FRAME_NOTE = ("non-primary diagnostic (R4): frames are correlated observations within videos and subjects, not "
              "independent samples; never used for selection or thresholds")
EER_NO_CROSSING = ("EER_UNDEFINED_NO_SIGN_CHANGE: D7 interpolates where APCER - BPCER changes sign over the section-15 "
                   "candidates; when live videos score exactly 1.0, APCER - BPCER can stay negative up to the largest "
                   "candidate (1.0) and D7 defines no value (owner ruling R3 A_NA_FAIL_CLOSED)")
STATUS_COMPLETE = "COMPLETE"
STATUS_FAIL_CLOSED = "FAIL_CLOSED_INCOMPLETE"


class EvaluationInputError(M.MetricError):
    """Prediction records or evaluation inputs that the evaluator refuses."""


def _need(cond: bool, msg: str) -> None:
    if not cond:
        raise EvaluationInputError(msg)


def check_threshold(threshold) -> float:
    _need(isinstance(threshold, float) and math.isfinite(threshold) and 0.0 <= threshold <= 1.0,
          f"frozen threshold {threshold!r} must be a finite float in [0, 1]")
    return threshold


def validate_frames(frames: Sequence[dict], *, attack_macros: Iterable[str]) -> dict:
    """Refuse invalid prediction records. attack_macros = the frozen spoof attack_macro vocabulary (attack_map_v1)."""
    macros = frozenset(attack_macros)
    _need(isinstance(frames, (list, tuple)) and len(frames) > 0, "no prediction records")
    ids, keys = set(), set()
    for f in frames:
        missing = [k for k in FRAME_KEYS if k not in f]
        _need(not missing, f"prediction record lacks {missing}")
        sid = f["sample_id"]
        _need(isinstance(sid, str) and sid != "", f"invalid sample_id {sid!r}")
        _need(sid not in ids, f"duplicate sample_id {sid}")
        ids.add(sid)
        _need(f["dataset"] in DATASETS, f"{sid}: dataset {f['dataset']!r} is missing or not one of {DATASETS}")
        _need(isinstance(f["video_id"], str) and f["video_id"] != "", f"{sid}: missing video_id")
        _need(isinstance(f["frame_index"], int) and not isinstance(f["frame_index"], bool),
              f"{sid}: invalid frame_index")
        k = (f["dataset"], f["video_id"], f["frame_index"])
        _need(k not in keys, f"duplicate frame identity {k}")
        keys.add(k)
        y = f["y_true"]
        _need(isinstance(y, int) and not isinstance(y, bool) and y in (0, 1), f"{sid}: invalid label {y!r}")
        p = f["p_frame"]
        _need(isinstance(p, float) and math.isfinite(p) and 0.0 <= p <= 1.0,
              f"{sid}: p_frame {p!r} is not a finite probability")
        if f.get("logit_hex") is not None:
            _need(M.sigmoid(float.fromhex(f["logit_hex"])) == p, f"{sid}: p_frame != sigmoid(logit)")
        am = f["attack_macro"]
        if y == 0:
            _need(am == "live", f"{sid}: live frame with attack_macro {am!r}")
        else:
            _need(am != "live", f"{sid}: spoof frame labelled attack_macro 'live'")
            _need(am is None or am in macros, f"{sid}: attack_macro {am!r} is not in the frozen vocabulary")
    return {"frames": len(frames), "videos": len({(f["dataset"], f["video_id"]) for f in frames})}


def check_population(frames: Sequence[dict], *, expected_sample_ids=None, expected_counts=None) -> dict:
    """Every authoritative sample has exactly one prediction and nothing else; per-dataset counts equal the frozen
    split counts ({dataset: {videos, frames, live_videos, spoof_videos}})."""
    out = {}
    if expected_sample_ids is not None:
        got = {f["sample_id"] for f in frames}
        exp = set(expected_sample_ids)
        missing, extra = exp - got, got - exp
        _need(not missing, f"{len(missing)} expected samples have no prediction (missing predictions)")
        _need(not extra, f"{len(extra)} predictions are not in the authoritative population")
        out["sample_ids"] = "EQUAL"
    if expected_counts is not None:
        obs = {}
        for ds in DATASETS:
            fr = [f for f in frames if f["dataset"] == ds]
            vids = {}
            for f in fr:
                vids.setdefault(f["video_id"], f["y_true"])
            obs[ds] = {"frames": len(fr), "videos": len(vids), "live_videos": sum(1 for y in vids.values() if y == 0),
                       "spoof_videos": sum(1 for y in vids.values() if y == 1)}
        exp = {ds: dict(expected_counts.get(ds, {"frames": 0, "videos": 0, "live_videos": 0, "spoof_videos": 0}))
               for ds in DATASETS}
        _need(obs == exp, f"population differs from the frozen split counts: {obs} != {exp}")
        out["counts"] = obs
    return out


def video_metrics(videos: Sequence[dict], threshold: float) -> dict:
    y = [v["y_true"] for v in videos]
    s = [v["video_score"] for v in videos]
    _need(0 in y and 1 in y, "the evaluated video set lacks live or spoof videos: the mandatory threshold-free "
                             "metrics (AUC, EER, TPR@FPR) are undefined -- refused")
    pred = M.predict_spoof(s, threshold, rule=RULE)
    c = M.confusion_counts(y, pred)
    r = M.rates_from_counts(c)
    try:
        eer, eer_reason = M.eer_linear_interpolation(y, s, rule=RULE), None
    except M.MetricError as e:
        if "do not cross" not in str(e):
            raise
        eer, eer_reason = None, EER_NO_CROSSING
    r.update({"AUC": M.auc(y, s), "EER": eer, "EER_reason": eer_reason, "F1_spoof": M.f1_spoof(y, pred)})
    for t in TPR_TARGETS:
        r[f"TPR@FPR={int(Fraction(t) * 100)}%"] = M.tpr_at_fpr(y, s, t, rule=RULE)
    r["counts"] = c
    return r


def dataset_metrics(videos: Sequence[dict], threshold: float) -> dict:
    """Spec 16 dataset-wise ACER/AUC (plus APCER/BPCER and counts) at the same frozen threshold. A dataset with one
    class has ACER and AUC N/A (SINGLE_CLASS_IN_DATASET); a dataset without videos is N/A (ABSENT_IN_SPLIT)."""
    sub = M.apply_frozen_threshold(list(videos), threshold, rule=RULE)["by_dataset"]
    out = {}
    for ds in DATASETS:
        if ds not in sub:
            out[ds] = {"status": "N/A", "reason": "ABSENT_IN_SPLIT"}
            continue
        r = dict(sub[ds])
        vv = [v for v in videos if v["dataset"] == ds]
        r["counts"] = {"live_videos": sum(1 for v in vv if v["y_true"] == 0),
                       "spoof_videos": sum(1 for v in vv if v["y_true"] == 1)}
        r["status"] = "VALID" if r["ACER"] is not None and r["AUC"] is not None else "N/A"
        r["reason"] = None if r["status"] == "VALID" else "SINGLE_CLASS_IN_DATASET"
        out[ds] = r
    return out


def attack_macro_apcer(videos: Sequence[dict], threshold: float, attack_macros: Iterable[str]) -> dict:
    """Spec 16 attack_macro-wise APCER over all evaluated spoof videos. Fail closed: if any spoof video has no valid
    attack_macro, the whole table is INVALID (no partial table, no imputation)."""
    macros = sorted(set(attack_macros))
    spoof = [v for v in videos if v["y_true"] == 1]
    bad = [v for v in spoof if v.get("attack_macro") not in macros]
    if bad:
        return {"status": "INVALID", "reason": "ATTACK_MACRO_LABEL_UNAVAILABLE", "invalid_videos": len(bad),
                "rows": [{"attack_macro": m, "APCER": None, "numerator": None, "denominator": None,
                          "reason": "ATTACK_MACRO_LABEL_UNAVAILABLE"} for m in macros]}
    pred = M.predict_spoof([v["video_score"] for v in spoof], threshold, rule=RULE)
    rows = []
    for m in macros:
        idx = [i for i, v in enumerate(spoof) if v["attack_macro"] == m]
        if not idx:
            rows.append({"attack_macro": m, "APCER": None, "numerator": None, "denominator": 0,
                         "reason": "ABSENT_IN_SPLIT"})
        else:
            n = sum(1 for i in idx if pred[i] == M.LIVE)
            rows.append({"attack_macro": m, "APCER": Fraction(n, len(idx)), "numerator": n, "denominator": len(idx),
                         "reason": None})
    return {"status": "VALID", "reason": None, "invalid_videos": 0, "rows": rows}


def frame_diagnostics(frames: Sequence[dict], threshold: float) -> dict:
    """T08 frame-level diagnostics: D9 rates at the frozen VIDEO threshold, plus (owner ruling R4) threshold-free
    frame ROC-AUC (metrics.auc) and EER (metrics.eer_linear_interpolation) on the frame scores with the frozen
    conventions. A frame EER without a sign change is N/A with the R3 reason; as a non-primary diagnostic it does not
    fail the primary video-level evaluation (disclosed in configs/amendments/m11_test_owner_rulings.yaml R3)."""
    r = M.frame_level_rates(list(frames), threshold, rule=RULE)
    y = [f["y_true"] for f in frames]
    s = [f["p_frame"] for f in frames]
    r["counts"] = M.confusion_counts(y, M.predict_spoof(s, threshold, rule=RULE))
    r["AUC"] = M.auc(y, s)
    try:
        r["EER"], r["EER_reason"] = M.eer_linear_interpolation(y, s, rule=RULE), None
    except M.MetricError as e:
        if "do not cross" not in str(e):
            raise
        r["EER"], r["EER_reason"] = None, EER_NO_CROSSING
    r["note"] = FRAME_NOTE
    return r


def evaluate(frames: Sequence[dict], threshold: float, *, attack_macros: Iterable[str], siw_token_to_macro: dict,
             expected_sample_ids=None, expected_counts=None) -> dict:
    """Full evaluation of one frozen detector's prediction records at its frozen VAL threshold."""
    threshold = check_threshold(threshold)
    macros = sorted(set(attack_macros))
    _need(set(siw_token_to_macro.values()) <= set(macros) and len(siw_token_to_macro) == 14,
          "SiW-Mv2 raw-token map must have 14 tokens mapping into the attack_macro vocabulary")
    validation = validate_frames(frames, attack_macros=macros)
    population = check_population(frames, expected_sample_ids=expected_sample_ids, expected_counts=expected_counts)
    videos = M.aggregate_videos(frames)
    vm = video_metrics(videos, threshold)
    am = attack_macro_apcer(videos, threshold, macros)
    raw = M.siw_raw_type_table(videos, threshold, siw_token_to_macro, rule=RULE)
    fail = []
    if vm["EER"] is None:
        fail.append("EER: " + vm["EER_reason"])
    if am["status"] != "VALID":
        fail.append("attack_macro_apcer: " + am["reason"])
    y = [v["y_true"] for v in videos]
    s = [v["video_score"] for v in videos]
    return {
        "status": STATUS_COMPLETE if not fail else STATUS_FAIL_CLOSED, "fail_closed": fail,
        "threshold": threshold, "threshold_hex": threshold.hex(), "decision_rule": RULE,
        "validation": validation, "population": population,
        "video_level": vm, "dataset_wise": dataset_metrics(videos, threshold), "attack_macro_apcer": am,
        "siwmv2_raw_type_apcer": raw, "frame_level": frame_diagnostics(frames, threshold),
        "curve_points": M.curve_points(y, s, rule=RULE),
        "videos": [{k: v[k] for k in ("dataset", "video_id", "y_true", "n_frames", "video_score")} for v in videos],
    }


# ------------------------------------------------------------------------------------------------ serialization
def exact(v):
    """Fraction -> {"exact": "n/d", "float": x}; None -> None; other values unchanged."""
    if isinstance(v, Fraction):
        return {"exact": f"{v.numerator}/{v.denominator}", "float": float(v)}
    return v


def to_jsonable(obj):
    if isinstance(obj, Fraction):
        return exact(obj)
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    return obj


def prediction_records(scored: Sequence[dict], threshold: float, *, run: dict, split: str, label: str,
                       split_manifest_sha256: str) -> list[dict]:
    """Spec 22.2 prediction rows (plus logit_hex and provenance), one per frame, ascending sample_id. `run` is the
    frozen inventory entry (group, track_id, detector_seed, checkpoint_*_sha256, run_id, selected_epoch)."""
    videos = {(v["dataset"], v["video_id"]): v for v in M.aggregate_videos(scored)}
    rows = []
    for f in sorted(scored, key=lambda r: r["sample_id"]):
        v = videos[(f["dataset"], f["video_id"])]
        rows.append({
            "sample_id": f["sample_id"], "dataset": f["dataset"], "subject_id_global": f["subject_id_global"],
            "video_id": f["video_id"], "frame_index": f["frame_index"], "y_true": f["y_true"],
            "attack_raw": f["attack_raw"], "attack_macro": f["attack_macro"],
            "content_group_id": f.get("content_group_id"), "p_frame": f["p_frame"], "threshold": threshold, "pred_frame": M.predict_spoof([f["p_frame"]], threshold, rule=RULE)[0],
            "video_score": v["video_score"], "pred_video": M.predict_spoof([v["video_score"]], threshold, rule=RULE)[0],
            "method_id": run["group"], "track_id": run["track_id"], "evaluator_id": "resnet18",
            "seed": run["detector_seed"], "checkpoint_sha256": run["checkpoint_state_sha256"],
            "split_manifest_sha256": split_manifest_sha256, "logit_hex": f["logit_hex"],
            "checkpoint_file_sha256": run["checkpoint_file_sha256"], "run_id": run["run_id"],
            "selected_epoch": run["selected_epoch"], "threshold_hex": threshold.hex(), "split": split, "label": label})
    return rows
