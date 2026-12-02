"""M11 TEST-evaluator metric qualification on SYNTHETIC prediction fixtures only (no TEST, no real data).

Each fixture's expected values were derived by hand (worked in the comments) and are also re-derived by the brute-force
oracle below, which shares no code with gpatbench/downstream/metrics.py or m11_evaluation.py (pairwise AUC, explicit
candidate enumeration, explicit line intersection for the EER). Runs under the laptop .venv (stdlib + numpy/pyarrow not
needed here).
"""
import itertools
import math
import random
import sys
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gpatbench.downstream import m11_bootstrap as BS  # noqa: E402
from gpatbench.downstream import m11_evaluation as E  # noqa: E402
from gpatbench.downstream import m11_reporting as REP  # noqa: E402

MACROS = ["makeup", "mask_2d", "mask_3d", "partial", "print", "replay"]
SIW = {"Replay": "replay", "Paper": "print", "Mask_PaperMask": "mask_2d", "Mask_HalfMask": "mask_3d",
       "Mask_TransparentMask": "mask_3d", "Silicone": "mask_3d", "Mannequin": "mask_3d", "Partial_Eye": "partial",
       "Partial_FunnyeyeGlasses": "partial", "Partial_Mouth": "partial", "Partial_PaperGlasses": "partial",
       "Makeup_Cosmetic": "makeup", "Makeup_Impersonation": "makeup", "Makeup_Obfuscation": "makeup"}
F = Fraction


# ------------------------------------------------------------------------------------------------ fixtures
def frame(sid, y, p, *, ds="casia_fasd", vid=None, fi=0, macro=None, raw=None, subj="s", cg=None):
    return {"sample_id": sid, "dataset": ds, "subject_id_global": subj, "video_id": vid or f"v_{sid}",
            "frame_index": fi, "y_true": y, "attack_raw": raw, "attack_macro": ("live" if y == 0 else (macro or "print")),
            "content_group_id": cg, "p_frame": float(p)}


def one_frame_videos(live, spoof, ds="casia_fasd"):
    fr = [frame(f"L{i}", 0, p, ds=ds) for i, p in enumerate(live)]
    fr += [frame(f"S{i}", 1, p, ds=ds) for i, p in enumerate(spoof)]
    return fr


def ev(frames, t, **kw):
    return E.evaluate(frames, float(t), attack_macros=MACROS, siw_token_to_macro=SIW, **kw)


# ------------------------------------------------------------------------------------------------ oracle
def o_candidates(s):
    u = sorted(set(s))
    return sorted({(a + b) / 2.0 for a, b in zip(u, u[1:])} | {0.0, 1.0})


def o_rates(y, s, t):
    nl, ns = y.count(0), y.count(1)
    fn = len([1 for a, b in zip(y, s) if a == 1 and b < t])
    fp = len([1 for a, b in zip(y, s) if a == 0 and b >= t])
    return F(fn, ns), F(fp, nl)


def o_auc(y, s):
    pos = [b for a, b in zip(y, s) if a == 1]
    neg = [b for a, b in zip(y, s) if a == 0]
    tot = sum(F(1) if p > n else F(1, 2) if p == n else F(0) for p in pos for n in neg)
    return tot / (len(pos) * len(neg))


def o_eer(y, s):
    pts = [o_rates(y, s, t) for t in o_candidates(s)]
    for a, b in pts:
        if a == b:
            return a
    for (a0, b0), (a1, b1) in zip(pts, pts[1:]):
        if a0 < b0 and a1 > b1:
            # a0 + l (a1 - a0) = b0 + l (b1 - b0)
            lam = (b0 - a0) / ((a1 - a0) - (b1 - b0))
            return a0 + lam * (a1 - a0)
    return None                             # no sign change: D7 defines no value


def o_tpr(y, s, x):
    ok = [1 - a for a, b in (o_rates(y, s, t) for t in o_candidates(s)) if b <= F(x)]
    return max(ok) if ok else None          # e.g. a live score of exactly 1.0 keeps BPCER > 0 at every candidate


def o_all(y, s, t):
    a, b = o_rates(y, s, t)
    nl, ns = y.count(0), y.count(1)
    tp = ns - a * ns
    fp = b * nl
    fn = a * ns
    acc = (tp + (nl - fp)) / (nl + ns)
    return {"APCER": a, "BPCER": b, "ACER": (a + b) / 2, "AUC": o_auc(y, s), "EER": o_eer(y, s), "accuracy": acc,
            "balanced_accuracy": 1 - (a + b) / 2, "F1_spoof": (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else None,
            "TPR@FPR=1%": o_tpr(y, s, "0.01"), "TPR@FPR=5%": o_tpr(y, s, "0.05")}


class HandFixtures(unittest.TestCase):
    """Expected values derived by hand; each also equals the oracle."""

    def check(self, frames, t, expected):
        r = ev(frames, t)["video_level"]
        vids = sorted({(f["dataset"], f["video_id"]) for f in frames})
        ys = [next(f["y_true"] for f in frames if (f["dataset"], f["video_id"]) == v) for v in vids]
        ss = [math.fsum(f["p_frame"] for f in frames if (f["dataset"], f["video_id"]) == v) /
              len([1 for f in frames if (f["dataset"], f["video_id"]) == v]) for v in vids]
        orc = o_all(ys, ss, float(t))
        for k, v in expected.items():
            self.assertEqual(r[k], v, k)
            self.assertEqual(orc[k], v, f"oracle {k}")
        for k in E.VIDEO_METRICS:
            self.assertEqual(r[k], orc[k], f"oracle/evaluator disagree on {k}")
        return r

    def test_perfect(self):
        self.check(one_frame_videos([0.1, 0.2], [0.8, 0.9]), 0.5,
                   {"APCER": 0, "BPCER": 0, "ACER": 0, "AUC": 1, "EER": 0, "accuracy": 1, "balanced_accuracy": 1,
                    "F1_spoof": 1, "TPR@FPR=1%": 1, "TPR@FPR=5%": 1})

    def test_reversed(self):
        # candidates 0, .15, .5, .85, 1 -> (APCER, BPCER) = (0,1) (1/2,1) (1,1) (1,1/2) (1,0): d = 0 at t = .5 -> EER 1
        self.check(one_frame_videos([0.8, 0.9], [0.1, 0.2]), 0.5,
                   {"APCER": 1, "BPCER": 1, "ACER": 1, "AUC": 0, "EER": 1, "accuracy": 0, "F1_spoof": 0,
                    "TPR@FPR=1%": 0, "TPR@FPR=5%": 0})

    def test_constant_scores_and_threshold_equality(self):
        # all scores 0.5 = threshold: '>=' predicts every video spoof. candidates {0, 1}: (0,1) -> (1,0);
        # EER by interpolation at lambda = 1/2 -> 1/2; F1 = 2*2 / (4 + 2 + 0) = 2/3
        self.check(one_frame_videos([0.5, 0.5], [0.5, 0.5]), 0.5,
                   {"APCER": 0, "BPCER": 1, "ACER": F(1, 2), "AUC": F(1, 2), "EER": F(1, 2), "accuracy": F(1, 2),
                    "F1_spoof": F(2, 3), "TPR@FPR=1%": 0})

    def test_threshold_equality_both_sides(self):
        # live 0.4 < t; spoof exactly at t is spoof; live exactly at t is spoof (D4 >=)
        r = self.check(one_frame_videos([0.4, 0.625], [0.625, 0.9]), 0.625, {"APCER": 0, "BPCER": F(1, 2)})
        self.assertEqual(r["counts"]["live_pred_spoof"], 1)
        r2 = ev(one_frame_videos([0.4, 0.625], [0.625, 0.9]), 0.625 + 2 ** -40)["video_level"]
        self.assertEqual((r2["APCER"], r2["BPCER"]), (F(1, 2), 0))

    def test_ties_auc(self):
        # pairs (.5,.3)=1 (.5,.5)=1/2 (.7,.3)=1 (.7,.5)=1 -> 7/8
        self.check(one_frame_videos([0.3, 0.5], [0.5, 0.7]), 0.5, {"AUC": F(7, 8)})

    def test_boundary_probabilities(self):
        fr = one_frame_videos([0.0, 0.0], [1.0, 1.0])
        self.check(fr, 1.0, {"APCER": 0, "BPCER": 0, "AUC": 1, "EER": 0})
        self.check(fr, 0.0, {"APCER": 0, "BPCER": 1, "ACER": F(1, 2)})

    def test_frame_eer_undefined_is_na_but_not_primary_failure(self):
        # frames: live video frames {1.0, 1.0} spoof {1.0, .5}; video scores live 1.0, spoof .75 -> video EER also N/A
        fr = [frame("l1", 0, 1.0, vid="L", fi=0), frame("l2", 0, 1.0, vid="L", fi=1),
              frame("s1", 1, 1.0, vid="S", fi=0), frame("s2", 1, 0.5, vid="S", fi=1),
              frame("l3", 0, 0.0, vid="L2"), frame("s3", 1, 1.0, vid="S2")]
        r = ev(fr, 0.5)
        fl = r["frame_level"]
        self.assertEqual(fl["EER"], o_eer([f["y_true"] for f in fr], [f["p_frame"] for f in fr]))
        if fl["EER"] is None:
            self.assertTrue(fl["EER_reason"].startswith("EER_UNDEFINED_NO_SIGN_CHANGE"))

    def test_eer_undefined_without_sign_change_fails_closed(self):
        # live {1.0, 1.0}, spoof {1.0, 0.5}: at the largest candidate t = 1, APCER = 1/2 < BPCER = 1 -> no crossing
        r = ev(one_frame_videos([1.0, 1.0], [1.0, 0.5]), 0.75)
        self.assertIsNone(r["video_level"]["EER"])
        self.assertTrue(r["video_level"]["EER_reason"].startswith("EER_UNDEFINED_NO_SIGN_CHANGE"))
        self.assertEqual(r["status"], E.STATUS_FAIL_CLOSED)
        self.assertIsNone(o_eer([0, 0, 1, 1], [1.0, 1.0, 1.0, 0.5]))

    def test_tpr_undefined_when_live_at_one(self):
        # a live video at score 1.0 is spoof at every candidate (max candidate is 1.0, D4 >=): BPCER >= 1/2 always
        r = self.check(one_frame_videos([0.0, 1.0], [0.5, 1.0]), 0.5, {"BPCER": F(1, 2)})
        self.assertIsNone(r["TPR@FPR=1%"])

    def test_class_imbalance(self):
        # spoof .1-.4 predicted live -> APCER 4/9; live .6 -> BPCER 1; ACER 13/18; acc 5/10; F1 = 10/(10+1+4) = 2/3
        self.check(one_frame_videos([0.6], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]), 0.5,
                   {"APCER": F(4, 9), "BPCER": 1, "ACER": F(13, 18), "accuracy": F(1, 2), "balanced_accuracy": F(5, 18),
                    "F1_spoof": F(2, 3)})

    def test_eer_interpolation(self):
        # live {.2,.5} spoof {.5,.8}: candidates .35 -> (0, 1/2), .65 -> (1/2, 0); lambda = 1/2 -> EER 1/4
        self.check(one_frame_videos([0.2, 0.5], [0.5, 0.8]), 0.5, {"EER": F(1, 4)})
        # live {.2,.6} spoof {.4,.8,.9}: .5 -> (1/3, 1/2), .7 -> (1/3, 0); lambda = 1/3 -> EER 1/3
        self.check(one_frame_videos([0.2, 0.6], [0.4, 0.8, 0.9]), 0.5, {"EER": F(1, 3)})

    def test_tpr_at_fpr_boundaries(self):
        # 100 live (98 @ .1, 1 @ .6, 1 @ .8), 6 spoof (2 each @ .5 .7 .9). At t = .65 BPCER = 1/100 exactly (<= 1%
        # admits equality) with TPR 2/3; at t = .3 BPCER = 2/100 with TPR 1 (admitted at 5%, not at 1%)
        live = [0.1] * 98 + [0.6, 0.8]
        spoof = [0.5, 0.5, 0.7, 0.7, 0.9, 0.9]
        self.check(one_frame_videos(live, spoof), 0.65, {"TPR@FPR=1%": F(2, 3), "TPR@FPR=5%": 1, "BPCER": F(1, 100)})

    def test_frame_to_video_aggregation(self):
        fr = [frame(f"a{i}", 1, p, vid="va", fi=i) for i, p in enumerate([0.25, 0.75, 1.0, 0.0])]   # mean .5
        fr += [frame(f"b{i}", 0, p, vid="vb", fi=i) for i, p in enumerate([0.5, 0.375])]          # mean .4375
        r = ev(fr, 0.5)
        v = {x["video_id"]: x for x in r["videos"]}
        self.assertEqual((v["va"]["video_score"], v["va"]["n_frames"]), (0.5, 4))
        self.assertEqual(v["vb"]["video_score"], 0.4375)
        self.assertEqual((r["video_level"]["APCER"], r["video_level"]["BPCER"]), (0, 0))
        # frame-level diagnostics at the video threshold (D9): spoof frames .25,.0 live -> 2/4; live .5 spoof -> 1/2
        self.assertEqual((r["frame_level"]["APCER"], r["frame_level"]["BPCER"]), (F(1, 2), F(1, 2)))
        # R4 frame AUC: spoof {.25,.75,1,0} vs live {.5,.375}: pairs > : .75,1 beat both (4), .25 none, 0 none -> 4/8
        self.assertEqual(r["frame_level"]["AUC"], F(1, 2))
        fy = [f["y_true"] for f in fr]
        fs = [f["p_frame"] for f in fr]
        self.assertEqual(r["frame_level"]["AUC"], o_auc(fy, fs))
        self.assertEqual(r["frame_level"]["EER"], o_eer(fy, fs))
        self.assertIn("correlated observations", r["frame_level"]["note"])
        self.assertEqual(r["validation"], {"frames": 6, "videos": 2})

    def test_same_video_id_in_two_datasets_is_two_videos(self):
        fr = [frame("x1", 0, 0.1, ds="casia_fasd", vid="v1"), frame("x2", 1, 0.9, ds="msu_mfsd", vid="v1"),
              frame("x3", 1, 0.8, ds="casia_fasd", vid="v2"), frame("x4", 0, 0.2, ds="msu_mfsd", vid="v2")]
        self.assertEqual(len(ev(fr, 0.5)["videos"]), 4)


class DatasetAndAttackWise(unittest.TestCase):
    def fixture(self):
        fr = one_frame_videos([0.1, 0.6], [0.7, 0.4], ds="casia_fasd")                # APCER 1/2 BPCER 1/2
        fr += [frame("m0", 0, 0.2, ds="msu_mfsd"), frame("m1", 1, 0.9, ds="msu_mfsd", macro="replay")]
        fr += [frame("w0", 0, 0.3, ds="siwmv2", subj=None),
               frame("w1", 1, 0.8, ds="siwmv2", macro="makeup", raw="Makeup_Cosmetic", subj=None),
               frame("w2", 1, 0.45, ds="siwmv2", macro="mask_3d", raw="Silicone", subj=None)]
        return fr

    def test_dataset_wise(self):
        r = ev(self.fixture(), 0.5)["dataset_wise"]
        # casia: pairs (.7>.1) (.7>.6) (.4>.1) (.4<.6) -> AUC 3/4
        self.assertEqual((r["casia_fasd"]["ACER"], r["casia_fasd"]["AUC"]), (F(1, 2), F(3, 4)))
        self.assertEqual((r["msu_mfsd"]["ACER"], r["msu_mfsd"]["AUC"]), (0, 1))
        # siwmv2: spoof .8 ok, .45 missed -> APCER 1/2; live .3 ok; AUC: (.8>.3) (.45>.3) = 1
        self.assertEqual((r["siwmv2"]["APCER"], r["siwmv2"]["BPCER"], r["siwmv2"]["AUC"]), (F(1, 2), 0, 1))

    def test_single_class_dataset_and_absent_dataset(self):
        fr = one_frame_videos([0.1], [0.9]) + [frame("m1", 1, 0.9, ds="msu_mfsd")]
        r = ev(fr, 0.5)["dataset_wise"]
        self.assertEqual((r["msu_mfsd"]["status"], r["msu_mfsd"]["reason"]), ("N/A", "SINGLE_CLASS_IN_DATASET"))
        self.assertIsNone(r["msu_mfsd"]["AUC"])
        self.assertEqual(r["siwmv2"], {"status": "N/A", "reason": "ABSENT_IN_SPLIT"})

    def test_attack_macro_table(self):
        r = ev(self.fixture(), 0.5)
        rows = {x["attack_macro"]: x for x in r["attack_macro_apcer"]["rows"]}
        self.assertEqual(sorted(rows), MACROS)                               # every macro listed
        # print: casia spoof .7 ok, .4 missed -> 1/2 ; replay 0/1 ; makeup 0/1 ; mask_3d 1/1 ; partial, mask_2d absent
        self.assertEqual((rows["print"]["numerator"], rows["print"]["denominator"]), (1, 2))
        self.assertEqual(rows["mask_3d"]["APCER"], 1)
        self.assertEqual(rows["partial"]["reason"], "ABSENT_IN_SPLIT")
        self.assertEqual(r["status"], "COMPLETE")

    def test_siw_raw_table(self):
        raw = ev(self.fixture(), 0.5)["siwmv2_raw_type_apcer"]
        self.assertEqual(raw["status"], "VALID")
        rows = {x["attack_raw"]: x for x in raw["rows"]}
        self.assertEqual(len(rows), 14)
        self.assertEqual((rows["Silicone"]["numerator"], rows["Silicone"]["denominator"]), (1, 1))
        self.assertEqual(rows["Paper"]["reason"], "ABSENT_IN_SPLIT")

    def test_siw_raw_table_invalid_coverage(self):
        fr = self.fixture()
        fr[-1]["attack_raw"] = "Replay"                                      # maps to replay, video says mask_3d
        raw = ev(fr, 0.5)["siwmv2_raw_type_apcer"]
        self.assertEqual((raw["status"], raw["reason"]), ("N/A", "RAW_LABEL_COVERAGE_INVALID"))
        self.assertTrue(all(x["APCER"] is None for x in raw["rows"]))

    def test_missing_attack_macro_fails_closed(self):
        fr = self.fixture()
        fr[3]["attack_macro"] = None                                         # a spoof video loses its attack label
        r = ev(fr, 0.5)
        self.assertEqual(r["status"], E.STATUS_FAIL_CLOSED)
        self.assertEqual(r["attack_macro_apcer"]["status"], "INVALID")
        self.assertTrue(all(x["APCER"] is None for x in r["attack_macro_apcer"]["rows"]))


class Refusals(unittest.TestCase):
    base = staticmethod(lambda: one_frame_videos([0.1, 0.2], [0.8, 0.9]))

    def refuse(self, frames, t=0.5, **kw):
        with self.assertRaises(E.EvaluationInputError):
            ev(frames, t, **kw)

    def test_missing_class(self):
        self.refuse(one_frame_videos([], [0.8, 0.9]))
        self.refuse(one_frame_videos([0.1, 0.2], []))

    def test_duplicates(self):
        fr = self.base()
        fr.append(dict(fr[0]))
        self.refuse(fr)                                                      # duplicate sample_id
        fr = self.base()
        fr.append(dict(fr[0], sample_id="dup"))
        self.refuse(fr)                                                      # duplicate (dataset, video, frame)

    def test_missing_and_extra_predictions(self):
        fr = self.base()
        ids = [f["sample_id"] for f in fr]
        self.refuse(fr, expected_sample_ids=ids + ["never_scored"])
        self.refuse(fr, expected_sample_ids=ids[1:])
        ev(fr, 0.5, expected_sample_ids=ids)                                 # exact set accepted

    def test_population_counts(self):
        fr = self.base()
        ok = {"casia_fasd": {"frames": 4, "videos": 4, "live_videos": 2, "spoof_videos": 2}}
        ev(fr, 0.5, expected_counts=ok)
        self.refuse(fr, expected_counts={"casia_fasd": dict(ok["casia_fasd"], spoof_videos=3)})

    def test_non_finite_and_out_of_range_scores(self):
        for bad in (float("nan"), float("inf"), -0.1, 1.1):
            fr = self.base()
            fr[0]["p_frame"] = bad
            self.refuse(fr)
        fr = self.base()
        fr[0]["p_frame"] = True
        self.refuse(fr)
        fr = self.base()
        fr[0]["p_frame"] = 1                                                 # int, not a float probability
        self.refuse(fr)

    def test_logit_mismatch(self):
        fr = self.base()
        fr[0]["logit_hex"] = (2.0).hex()                                     # sigmoid(2) != 0.1
        self.refuse(fr)
        fr[0]["logit_hex"] = None
        ev(fr, 0.5)

    def test_invalid_labels(self):
        for bad in (2, -1, None, "1", True, 1.0):
            fr = self.base()
            fr[2]["y_true"] = bad
            self.refuse(fr)
        fr = self.base()
        fr[0]["attack_macro"] = "print"                                      # live labelled as an attack
        self.refuse(fr)
        fr = self.base()
        fr[2]["attack_macro"] = "live"                                       # spoof labelled live
        self.refuse(fr)
        fr = self.base()
        fr[2]["attack_macro"] = "invented_attack"                            # not in the frozen vocabulary
        self.refuse(fr)

    def test_missing_metadata_and_identities(self):
        for key in ("dataset", "video_id", "attack_macro", "subject_id_global", "frame_index"):
            fr = self.base()
            del fr[0][key]
            self.refuse(fr)
        for bad_ds in (None, "", "replay_attack"):
            fr = self.base()
            fr[0]["dataset"] = bad_ds
            self.refuse(fr)
        fr = self.base()
        fr[0]["video_id"] = None
        self.refuse(fr)

    def test_mixed_labels_or_attack_within_video(self):
        fr = [frame("a", 1, 0.9, vid="v"), frame("b", 0, 0.1, vid="v", fi=1)] + self.base()
        with self.assertRaises(E.M.MetricError):
            ev(fr, 0.5)
        fr = [frame("a", 1, 0.9, vid="v", macro="print"), frame("b", 1, 0.8, vid="v", fi=1, macro="replay")] + self.base()
        with self.assertRaises(E.M.MetricError):
            ev(fr, 0.5)

    def test_threshold_must_be_frozen_float(self):
        for bad in (float("nan"), 1.5, -0.1, None, "0.5", 1):
            with self.assertRaises(E.EvaluationInputError):
                E.check_threshold(bad)

    def test_empty(self):
        self.refuse([])


class OracleRandomized(unittest.TestCase):
    def test_random_fixtures_match_oracle(self):
        rng = random.Random(20261202)
        for trial in range(150):
            nl, ns = rng.randint(1, 12), rng.randint(1, 12)
            grid = [i / 16 for i in range(17)]                               # dyadic: exact means, many ties
            live = [rng.choice(grid) for _ in range(nl)]
            spoof = [rng.choice(grid) for _ in range(ns)]
            t = rng.choice(grid + [rng.random()])
            r = ev(one_frame_videos(live, spoof), t)["video_level"]
            y = [0] * nl + [1] * ns
            orc = o_all([0] * nl + [1] * ns, live + spoof, t)
            for k in E.VIDEO_METRICS:
                self.assertEqual(r[k], orc[k], (trial, k, live, spoof, t))
            f = ev(one_frame_videos(live, spoof), t)["frame_level"]
            self.assertEqual((f["AUC"], f["EER"]), (o_auc(y, live + spoof), o_eer(y, live + spoof)))


class SeedAggregation(unittest.TestCase):
    def test_mean_and_sample_sd(self):
        st = REP.seed_stat({42: F(1, 10), 1337: F(2, 10), 2026: F(3, 10)})
        self.assertAlmostEqual(st["mean"], 0.2, places=15)
        self.assertAlmostEqual(st["sample_std"], 0.1, places=15)              # n - 1 denominator
        st = REP.seed_stat({42: F(0), 1337: F(1, 2), 2026: F(1)})
        self.assertEqual(st["mean"], 0.5)
        self.assertEqual(st["sample_std"], 0.5)                               # sqrt((1/4 + 0 + 1/4) / 2)
        self.assertEqual(REP.seed_stat({42: 1, 1337: 1, 2026: 1})["sample_std"], 0.0)

    def test_na_in_any_seed_is_na(self):
        st = REP.seed_stat({42: F(1, 10), 1337: None, 2026: F(3, 10)})
        self.assertEqual((st["status"], st["mean"]), ("N/A", None))
        self.assertIn("1337", st["reason"])

    def test_seed_set_is_frozen(self):
        with self.assertRaises(REP.ReportingError):
            REP.seed_stat({42: 0.1, 1337: 0.2})
        with self.assertRaises(REP.ReportingError):
            REP.seed_stat({42: 0.1, 1337: 0.2, 2026: 0.3, 7: 0.4})


# -------------------------------------------------------------------------------- 24-run synthetic reporting
GROUPS = ["E00", "E01", "E02", "E03", "E04", "E05", "E06b", "E06c"]
TRACKS = {"E00": "binary", "E06b": "B_NATIVE_FULL_SECONDARY",
          **{g: "A_FAIR_COMMON_IDENTITY_FREE" for g in ("E01", "E02", "E03", "E04", "E05", "E06c")}}


def synthetic_inventory():
    inv = []
    for s in (42, 1337, 2026):
        for i, g in enumerate(GROUPS):
            t = 0.5 + (i - 4) / 64
            inv.append({"group": g, "detector_seed": s, "track_id": TRACKS[g], "method_name": g,
                        "checkpoint_file_sha256": f"{g}{s}".ljust(64, "0"), "frozen_val_threshold_hex": t.hex()})
    return inv


def synthetic_results(inv):
    rng = random.Random(7)
    out = []
    for r in inv:
        fr = []
        for ds in E.DATASETS:
            for j in range(4):
                subj = None if ds == "siwmv2" else f"{ds}::{j % 2}"
                fr.append(frame(f"{ds}L{j}", 0, rng.choice([i / 32 for i in range(20)]), ds=ds, subj=subj,
                                cg=f"cgL{j}" if ds == "siwmv2" else None))
                m = MACROS[j % len(MACROS)]
                raw = next(k for k, v in SIW.items() if v == m) if ds == "siwmv2" else None
                fr.append(frame(f"{ds}S{j}", 1, rng.choice([i / 32 for i in range(12, 33)]), ds=ds, macro=m, raw=raw,
                                subj=subj, cg=f"cgS{j}" if ds == "siwmv2" else None))
        t = float.fromhex(r["frozen_val_threshold_hex"])
        bs = BS.bootstrap(fr, t, group=r["group"], seed=r["detector_seed"], n_rep=200)
        bs.pop("replicates")
        out.append({"group": r["group"], "seed": r["detector_seed"], "track_id": r["track_id"],
                    "checkpoint_file_sha256": r["checkpoint_file_sha256"], "threshold_hex": t.hex(),
                    "evaluation": ev(fr, t), "bootstrap": bs})
    return out


class TrackSeparationAndProvenance(unittest.TestCase):
    def setUp(self):
        self.inv = synthetic_inventory()
        self.res = synthetic_results(self.inv)

    def test_tables_separate_e06b(self):
        import csv
        import io
        T = REP.build_tables(self.res, self.inv, label="SYNTHETIC_FIXTURE")

        def rows(name):
            return list(csv.DictReader(io.StringIO(T[name].decode())))
        prim = rows("T06_downstream_resnet18_video_primary.csv")
        sec = rows("T06b_downstream_resnet18_video_E06b_native_secondary.csv")
        self.assertEqual([r["method_id"] for r in prim], ["E00", "E01", "E02", "E03", "E04", "E05", "E06c"])
        self.assertEqual([r["method_id"] for r in sec], ["E06b"])
        self.assertEqual(sec[0]["track_id"], "B_NATIVE_FULL_SECONDARY")
        self.assertNotIn("E06b", [r["method_id"] for r in rows("T06c_downstream_resnet18_video_secondary_metrics_primary.csv")])
        bs = {(r["group"], r["seed"]): r["bootstrap"] for r in self.res}
        for r in prim + sec:
            for m in ("ACER", "AUC"):
                for s_ in (42, 1337, 2026):
                    x = bs[(r["method_id"], s_)]["metrics"][m]
                    want = f"[{x['lower']:.4f}, {x['upper']:.4f}]" if x["status"] == "VALID" else f"N/A ({x['reason']})"
                    self.assertEqual(r[f"ci95_{m}_seed{s_}"], want)
        t6e = rows("T06e_bootstrap_ci_per_seed.csv")
        self.assertEqual(len(t6e), 24 * 2)
        self.assertTrue(all(r["scope"].startswith("per detector seed") and r["rng_domain"].startswith(
            "gpatbench.m11.bootstrap.v1|") for r in t6e))
        a01 = rows("A01_E06b_vs_E06c_descriptive_cross_track.csv")
        self.assertEqual(len(a01), 3 * len(E.VIDEO_METRICS))
        ev_ = {(r["group"], r["seed"]): r["evaluation"]["video_level"] for r in self.res}
        for r in a01:
            d = ev_[("E06b", int(r["seed"]))][r["metric"]] - ev_[("E06c", int(r["seed"]))][r["metric"]]
            self.assertEqual(F(r["difference_exact"]), d)
            self.assertEqual((r["E06b_track"], r["E06c_track"]), ("B_NATIVE_FULL_SECONDARY", "A_FAIR_COMMON_IDENTITY_FREE"))
            self.assertIn("not a controlled estimate", r["caveat"])
        t08 = rows("T08_downstream_frame.csv")
        self.assertTrue(all("AUC_mean" in r and "EER_mean" in r and "correlated observations" in r["note"] for r in t08))
        self.assertEqual(len(T), 12)
        self.assertTrue(all(r["view"] == "RAW_MATCHED" for r in prim))
        # mean/sd in the table equal an independent recomputation from the per-seed exact values
        e01 = prim[1]
        vals = [float(r["evaluation"]["video_level"]["ACER"]) for r in self.res if r["group"] == "E01"]
        m = sum(vals) / 3
        self.assertAlmostEqual(float(e01["ACER_mean"]), m, places=12)
        self.assertAlmostEqual(float(e01["ACER_sd"]), math.sqrt(sum((v - m) ** 2 for v in vals) / 2), places=12)
        self.assertEqual(len(rows("T13b_attackwise_apcer_siwmv2_raw14.csv")), 8 * 14)
        self.assertEqual(len(rows("T14_datasetwise_metrics.csv")), 8 * 3)
        self.assertEqual(len(rows("T06_per_run_video_metrics_exact.csv")), 24 * len(E.VIDEO_METRICS))

    def test_mislabelled_track_refused(self):
        self.res[6]["track_id"] = "A_FAIR_COMMON_IDENTITY_FREE"              # E06b seed 42 relabelled as track A
        with self.assertRaises(REP.ReportingError):
            REP.build_tables(self.res, self.inv, label="X")

    def test_pooling_guard(self):
        with self.assertRaises(REP.ReportingError):
            REP._assert_tracks([{"track_id": "B_NATIVE_FULL_SECONDARY"}], REP.PRIMARY_TRACKS)

    def test_missing_duplicate_or_substituted_runs_refused(self):
        for mutate in (lambda r: r.pop(),
                       lambda r: r.append(dict(r[0])),
                       lambda r: r[0].update(checkpoint_file_sha256="f" * 64),
                       lambda r: r[0].update(threshold_hex=(0.5).hex()),
                       lambda r: r[0].update(seed=7)):
            res = synthetic_results(self.inv)
            mutate(res)
            with self.assertRaises(REP.ReportingError):
                REP.build_tables(res, self.inv, label="X")

    def test_missing_or_foreign_bootstrap_refused(self):
        for mutate in (lambda r: r[0].pop("bootstrap"),
                       lambda r: r[0].update(bootstrap=r[1]["bootstrap"]),
                       lambda r: r[0]["bootstrap"]["metrics"]["ACER"].update(point_estimate=0.123)):
            res = synthetic_results(self.inv)
            mutate(res)
            with self.assertRaises(REP.ReportingError):
                REP.build_tables(res, self.inv, label="X")

    def test_fail_closed_run_blocks_reporting(self):
        self.res[3]["evaluation"] = dict(self.res[3]["evaluation"], status=E.STATUS_FAIL_CLOSED,
                                         fail_closed=["attack_macro_apcer: ATTACK_MACRO_LABEL_UNAVAILABLE"])
        with self.assertRaises(REP.ReportingError):
            REP.build_tables(self.res, self.inv, label="X")


if __name__ == "__main__":
    unittest.main()
