"""M11 owner ruling R2: cluster-bootstrap CI qualification on SYNTHETIC fixtures only (numpy; laptop .venv).

Covers reproducibility, the RNG identity, the cross-numpy-version draw stream (pinned digests computed identically under
numpy 2.4.6 on the host science env and 2.5.3 on the laptop), stratified cluster resampling with multiplicity (every
replicate re-derived by brute-force expansion through the frozen metrics.py), CI boundaries and the percentile
definition, degenerate replicates (never dropped; CI N/A), and cluster-id fail-closed refusals.
"""
import hashlib
import random
import sys
import unittest
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from gpatbench.downstream import m11_bootstrap as BS, metrics as M  # noqa: E402

PINNED_DRAW_DIGESTS = {   # sha256 of int64-LE draws, 10,000 replicates x datasets of sizes (8, 5, 249)
    "gpatbench.m11.bootstrap.v1|E00|42|ACER": "054ebb767bb70e9fd28b598e19d0f1591fe78dfa9e2f8b3f9a580e4136274a31",
    "gpatbench.m11.bootstrap.v1|E06b|2026|AUC": "69591df8135bc8b2dd66d21d4ce011ed73570a16bda664495ff222adc86fcf85"}


def fx(sid, ds, video, y, p, *, subj=None, cg=None, fi=0):
    return {"sample_id": sid, "dataset": ds, "video_id": video, "frame_index": fi, "y_true": y, "p_frame": float(p),
            "subject_id_global": subj, "content_group_id": cg, "attack_macro": "live" if y == 0 else "print",
            "attack_raw": None}


def fixture(seed=1, casia=4, msu=3, siw=20, frames=2):
    rng = random.Random(seed)
    fr = []
    for ds, n in (("casia_fasd", casia), ("msu_mfsd", msu)):
        for c in range(n):
            for v in range(4):
                y = v % 2
                for f in range(frames):
                    fr.append(fx(f"{ds}{c}{v}{f}", ds, f"{ds}/s{c}/v{v}", y, rng.choice([i / 16 for i in range(17)]),
                                 subj=f"{ds}::{c}", fi=f))
    for c in range(siw):
        for v in range(1 + c % 2):
            y = c % 2
            fr.append(fx(f"w{c}{v}", "siwmv2", f"siw/{c}/{v}", y, rng.choice([i / 16 for i in range(17)]),
                         cg=f"cg{c:03d}"))
    return fr


class RngIdentity(unittest.TestCase):
    def test_identity_formula(self):
        r = BS.rng_identity("E04", 1337, "AUC")
        d = "gpatbench.m11.bootstrap.v1|E04|1337|AUC"
        self.assertEqual(r["domain"], d)
        self.assertEqual(r["seed_int"], int.from_bytes(hashlib.sha256(d.encode("utf-8")).digest(), "big"))
        a = BS.make_rng("E04", 1337, "AUC").integers(0, 1000, 50)
        b = np.random.Generator(np.random.PCG64(r["seed_int"])).integers(0, 1000, 50)
        self.assertEqual(a.tolist(), b.tolist())

    def test_pinned_cross_version_draw_stream(self):
        for dom, want in PINNED_DRAW_DIGESTS.items():
            _, g, s, m = dom.split("|")
            rng = BS.make_rng(g, int(s), m)
            h = hashlib.sha256()
            for _ in range(10000):
                for n in (8, 5, 249):
                    h.update(rng.integers(0, n, size=n).astype("<i8").tobytes())
            self.assertEqual(h.hexdigest(), want, f"numpy {np.__version__} changed the PCG64 draw stream")

    def test_streams_differ_by_group_seed_metric(self):
        fr = fixture()
        a = BS.bootstrap(fr, 0.5, group="E01", seed=42, n_rep=300)
        b = BS.bootstrap(fr, 0.5, group="E01", seed=42, n_rep=300)
        self.assertEqual(a["replicates"], b["replicates"])                    # reproducible
        self.assertEqual(a["metrics"], b["metrics"])
        c = BS.bootstrap(fr, 0.5, group="E01", seed=1337, n_rep=300)
        d = BS.bootstrap(fr, 0.5, group="E02", seed=42, n_rep=300)
        self.assertNotEqual(a["replicates"]["AUC"], c["replicates"]["AUC"])
        self.assertNotEqual(a["replicates"]["AUC"], d["replicates"]["AUC"])


class ClusterResampling(unittest.TestCase):
    def test_every_replicate_equals_brute_force_expansion(self):
        fr = fixture()
        t = 0.5
        res = BS.bootstrap(fr, t, group="E03", seed=2026, n_rep=400)
        videos = BS.cluster_videos(fr)
        des = BS.design(videos)
        for metric in BS.METRICS:
            rng = BS.make_rng("E03", 2026, metric)
            for b in range(400):
                y, s = [], []
                for ds, cs in des["clusters"].items():
                    draws = rng.integers(0, len(cs), size=len(cs)).tolist()
                    self.assertEqual(len(draws), len(cs))                     # stratified: n_d draws per dataset
                    for j, k in Counter(draws).items():
                        for v in videos:                                     # every video of the cluster, k times
                            if v["dataset"] == ds and v["cluster"] == cs[j]:
                                y += [v["y_true"]] * k
                                s += [v["video_score"]] * k
                if metric == "ACER":
                    want = M.rates_from_counts(M.confusion_counts(y, M.predict_spoof(s, t, rule=BS.RULE)))["ACER"]
                else:
                    want = M.auc(y, s)
                self.assertEqual(res["replicates"][metric][b], float(want), (metric, b))

    def test_point_estimate_and_percentile(self):
        fr = fixture(seed=5)
        r = BS.bootstrap(fr, 0.5, group="E05", seed=42)
        v = [M.aggregate_videos(fr)]
        y = [x["y_true"] for x in v[0]]
        s = [x["video_score"] for x in v[0]]
        self.assertEqual(r["metrics"]["AUC"]["point_estimate"], float(M.auc(y, s)))
        self.assertEqual(r["metrics"]["AUC"]["point_exact"], str(M.auc(y, s)))
        for m in BS.METRICS:
            x = r["metrics"][m]
            self.assertEqual(r["n_resamples"], 10000)
            self.assertEqual((x["valid_replicates"], x["undefined_replicates"]), (10000, 0))
            lo, up = np.quantile(np.array(r["replicates"][m]), [0.025, 0.975], method="linear").tolist()
            self.assertEqual((x["lower"], x["upper"]), (lo, up))
            srt = sorted(r["replicates"][m])                                 # type-7 by hand: h = (n-1) p
            for p, got in ((0.025, lo), (0.975, up)):
                h = (10000 - 1) * p
                k = int(h)
                self.assertAlmostEqual(got, srt[k] + (h - k) * (srt[k + 1] - srt[k]), places=15)
            self.assertLessEqual(x["lower"], x["upper"])
        self.assertEqual(r["clusters_per_dataset"], {"casia_fasd": 4, "msu_mfsd": 3, "siwmv2": 20})
        self.assertIn("proxy for subject", r["units"]["siwmv2"])

    def test_ci_boundaries_perfect_and_reversed(self):
        fr = [dict(f, p_frame=1.0 if f["y_true"] else 0.0) for f in fixture()]
        r = BS.bootstrap(fr, 0.5, group="E00", seed=42, n_rep=500)
        self.assertEqual((r["metrics"]["ACER"]["lower"], r["metrics"]["ACER"]["upper"]), (0.0, 0.0))
        self.assertEqual((r["metrics"]["AUC"]["lower"], r["metrics"]["AUC"]["upper"]), (1.0, 1.0))
        fr = [dict(f, p_frame=0.0 if f["y_true"] else 1.0) for f in fixture()]
        r = BS.bootstrap(fr, 0.5, group="E00", seed=42, n_rep=500)
        self.assertEqual((r["metrics"]["ACER"]["lower"], r["metrics"]["ACER"]["upper"]), (1.0, 1.0))
        self.assertEqual((r["metrics"]["AUC"]["lower"], r["metrics"]["AUC"]["upper"]), (0.0, 0.0))

    def test_threshold_never_refitted(self):
        fr = fixture()
        a = BS.bootstrap(fr, 0.25, group="E00", seed=42, n_rep=300)
        b = BS.bootstrap(fr, 0.75, group="E00", seed=42, n_rep=300)
        self.assertNotEqual(a["replicates"]["ACER"], b["replicates"]["ACER"])
        self.assertEqual(a["replicates"]["AUC"], b["replicates"]["AUC"])     # AUC is threshold-free


class Degenerate(unittest.TestCase):
    def test_single_class_replicates_are_counted_not_dropped(self):
        # SiW-Mv2 only, one live and one spoof content group: P(single-class replicate) = 1/2
        fr = [fx("a", "siwmv2", "v1", 0, 0.2, cg="g1"), fx("b", "siwmv2", "v2", 1, 0.8, cg="g2")]
        r = BS.bootstrap(fr, 0.5, group="E00", seed=42)
        for m in BS.METRICS:
            x = r["metrics"][m]
            self.assertEqual(len(r["replicates"][m]), 10000)                 # number of resamples unchanged
            und = sum(1 for v in r["replicates"][m] if v is None)
            self.assertGreater(und, 0)
            self.assertEqual((x["status"], x["lower"], x["upper"]), ("N/A", None, None))
            self.assertEqual(x["reason"], f"UNDEFINED_REPLICATES:{und}/10000")
            self.assertEqual(x["valid_replicates"] + x["undefined_replicates"], 10000)

    def test_original_set_without_a_class_is_refused(self):
        fr = [fx("a", "siwmv2", "v1", 1, 0.2, cg="g1"), fx("b", "siwmv2", "v2", 1, 0.8, cg="g2")]
        with self.assertRaises(M.MetricError):
            BS.bootstrap(fr, 0.5, group="E00", seed=42, n_rep=10)


class ClusterIdFailClosed(unittest.TestCase):
    def test_missing_varying_and_cross_dataset_ids(self):
        base = fixture()
        cases = []
        f1 = [dict(f) for f in base]
        f1[0]["subject_id_global"] = None                                    # CASIA frame without subject
        cases.append(f1)
        f2 = [dict(f) for f in base]
        i = next(k for k, f in enumerate(f2) if f["dataset"] == "siwmv2")
        f2[i]["content_group_id"] = ""                                       # SiW-Mv2 without content group
        cases.append(f2)
        f3 = [dict(f) for f in base]
        f3[1]["subject_id_global"] = "casia_fasd::other"                     # varies within a video (frame 1 of v0)
        cases.append(f3)
        f4 = [dict(f, subject_id_global="shared") if f["dataset"] in ("casia_fasd", "msu_mfsd") else dict(f)
              for f in base]                                                 # one id in two datasets
        cases.append(f4)
        f5 = [dict(f) for f in base] + [dict(base[0], sample_id="x", dataset="replay_attack")]
        cases.append(f5)
        for c in cases:
            with self.assertRaises((BS.ClusterIdUnavailable, M.MetricError)):
                BS.bootstrap(c, 0.5, group="E00", seed=42, n_rep=10)

    def test_siw_subject_id_is_not_used(self):
        fr = fixture()
        a = BS.bootstrap(fr, 0.5, group="E00", seed=42, n_rep=200)
        fr2 = [dict(f, subject_id_global="ignored") if f["dataset"] == "siwmv2" else f for f in fr]
        b = BS.bootstrap(fr2, 0.5, group="E00", seed=42, n_rep=200)
        self.assertEqual(a["replicates"], b["replicates"])


if __name__ == "__main__":
    unittest.main()
