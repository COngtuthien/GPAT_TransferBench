"""Unit tests for the GPAT Phase 3A/B research package (synthetic data only; never touches real images)."""
from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'src'))
REPO = Path(os.environ.get('P3_REPO_ROOT', HERE.parents[2]))

from p3 import common as C  # noqa: E402
from p3 import firewall as FW  # noqa: E402
from p3 import haar_ref  # noqa: E402
from p3.residuals import constrained_approx, library  # noqa: E402
from p3.stats import ClusterBootstrap, bh_fdr, cliffs_delta, video_level  # noqa: E402

HAVE_TORCH = all(importlib.util.find_spec(m) for m in ('torch', 'ptwt', 'pywt'))
HAVE_SK = importlib.util.find_spec('sklearn') is not None and importlib.util.find_spec('scipy') is not None


def _prod():
    from p3.prod import import_production
    import json
    exp = json.loads((HERE.parent / 'configs/expected_production_hashes.json').read_text())['files']
    return import_production(REPO, exp)[0]


class HaarReference(unittest.TestCase):
    def test_perfect_reconstruction_and_parseval(self):
        x = np.random.default_rng(42).normal(size=(2, 3, 32, 32))
        b = haar_ref.forward(x)
        self.assertLess(np.abs(haar_ref.inverse(*b) - x).max(), 1e-13)
        self.assertAlmostEqual(sum((t ** 2).sum() for t in b), (x ** 2).sum(), places=9)

    def test_matrix_orthonormal(self):
        m = haar_ref.matrix_1d(16)
        self.assertLess(np.abs(m @ m.T - np.eye(16)).max(), 1e-14)

    def test_block_mean_is_half_LL(self):
        x = np.random.default_rng(1).uniform(-1, 1, (3, 8, 8))
        self.assertLess(np.abs(haar_ref.block_means(x) - haar_ref.forward(x)[0] / 2).max(), 1e-15)

    def test_stripe_band_responses(self):
        yy, xx = np.meshgrid(np.arange(8), np.arange(8), indexing='ij')
        h = ((-1.0) ** yy)[None]                      # horizontal stripes: variation along y
        v = ((-1.0) ** xx)[None]
        A, R, Cc, D = haar_ref.forward(h)
        self.assertGreater((R ** 2).sum(), 0)
        self.assertEqual((Cc ** 2).sum() + (D ** 2).sum() + (A ** 2).sum(), 0)
        A, R, Cc, D = haar_ref.forward(v)
        self.assertGreater((Cc ** 2).sum(), 0)
        self.assertEqual((R ** 2).sum() + (D ** 2).sum(), 0)


class Approximation(unittest.TestCase):
    def test_box_projection_equals_formula_and_bounds(self):
        lib = library()
        for item in lib[::7]:
            r = item['shape'] * 0.3
            for g, a in ((0.0, 0.15), (0.10, 0.05), (0.02, 0.02)):
                rhat, p = constrained_approx(r, g, a)
                se = ((rhat - r) ** 2).sum()
                self.assertAlmostEqual(se, p['E_min_formula'], delta=1e-9 * max(1, se))
                self.assertLessEqual(np.abs(rhat).max(), (g * 0.05 + 3 * a) / 2 + 1e-12)
                self.assertLessEqual(np.abs(haar_ref.block_means(rhat)).max(), g * 0.05 / 2 + 1e-12)
                if g == 0.0:
                    self.assertLess(np.abs(haar_ref.forward(rhat)[0]).max(), 1e-12)

    def test_constant_offset_unreachable_at_gamma0(self):
        r = np.full((3, 256, 256), 0.1)
        rhat, p = constrained_approx(r, 0.0, 0.15)
        self.assertLess(np.abs(rhat).max(), 1e-15)
        self.assertAlmostEqual(p['E_r_LL'] / (r ** 2).sum(), 1.0, places=12)

    def test_uint8_rule_half_even_and_clip(self):
        from p3.approx import teacher_uint8_np
        np.testing.assert_array_equal(teacher_uint8_np(np.array([-2.0, -1.0, 1.0, 2.0])), [0, 0, 255, 255])
        for half, expect in ((0.5, 0.0), (2.5, 2.0), (3.5, 4.0)):
            x = 2 * half / 255 - 1
            if (x + 1.0) * 0.5 * 255.0 == half:          # exact tie representable -> half to even
                self.assertEqual(teacher_uint8_np(np.array([x]))[0], expect)

    def test_fast_stage_metrics_equal_reference(self):
        from p3 import approx as AP
        X = np.round((np.random.default_rng(0).uniform(-1, 1, (3, 3, 32, 32)) + 1) * 127.5) / 127.5 - 1
        r = np.random.default_rng(1).normal(0, 0.3, (3, 32, 32))
        rhat, _ = constrained_approx(r, 0.10, 0.15)
        fast = AP.background_stage(X, rhat, r)
        nat = X + rhat
        for st, xs in (('clipped', np.clip(nat, -1, 1)), ('uint8_decoded', AP.teacher_uint8_np(nat) / 127.5 - 1)):
            ref = AP.stage_metrics(xs, X, nat, r, haar_ref.forward(X)[0], haar_ref.block_means(X))
            for k in ('rel_err_vs_r_star', 'block_mean_drift_max', 'LL_rel_err', 'frac_modified_vs_native', 'pixel_rmse_vs_target'):
                np.testing.assert_allclose(fast[st][k], ref[k], rtol=1e-6, atol=1e-12, err_msg=f'{st}:{k}')

    def test_block_projection(self):
        from p3.export_audit import project_block_mean_box
        rng = np.random.default_rng(3)
        xt = rng.uniform(-1, 1, (2, 3, 16, 16))
        x = xt + rng.normal(0, 0.5, xt.shape)
        z = project_block_mean_box(x, haar_ref.block_means(xt))
        self.assertLess(np.abs(haar_ref.block_means(z) - haar_ref.block_means(xt)).max(), 1e-9)
        self.assertTrue(((z >= -1) & (z <= 1)).all())


class Statistics(unittest.TestCase):
    def test_cliffs_delta(self):
        self.assertEqual(cliffs_delta([3, 4], [1, 2]), 1.0)
        self.assertEqual(cliffs_delta([1, 2], [3, 4]), -1.0)
        self.assertEqual(cliffs_delta([1, 2], [1, 2]), 0.0)
        x, y = np.random.default_rng(0).normal(size=50), np.random.default_rng(1).normal(size=40)
        brute = np.mean([np.sign(a - b) for a in x for b in y])
        self.assertAlmostEqual(cliffs_delta(x, y), brute, places=12)

    def test_bh(self):
        p = np.array([0.01, 0.04, 0.03, 0.2, np.nan])
        q = bh_fdr(p)
        np.testing.assert_allclose(q[:4], [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.2], rtol=1e-12)   # step-up: min over k>=i of p_(k) m / k
        self.assertTrue(np.isnan(q[4]))

    def test_video_level_and_constant_metadata(self):
        df = pd.DataFrame({'dataset': ['a'] * 4, 'video_id': ['v1', 'v1', 'v2', 'v2'], 'allocation_group_id': ['g1', 'g1', 'g2', 'g2'],
                           'label_binary': [0, 0, 1, 1], 'attack_macro': ['live', 'live', 'print', 'print'], 'f': [1.0, 3.0, 5.0, 7.0]})
        v = video_level(df, ['f'])
        self.assertEqual(v.f.tolist(), [2.0, 6.0])
        df.loc[1, 'label_binary'] = 1
        with self.assertRaises(ValueError):
            video_level(df, ['f'])

    def test_cluster_bootstrap_deterministic(self):
        g = np.repeat(np.arange(10), 4)
        c = np.tile([True, False], 20)
        v = np.random.default_rng(0).normal(size=40)
        a = ClusterBootstrap(g, c, B=200, seed=42).ci(v)[:2]
        b = ClusterBootstrap(g, c, B=200, seed=42).ci(v)[:2]
        self.assertEqual(a, b)


@unittest.skipUnless(HAVE_SK, 'sklearn/scipy unavailable')
class GroupCV(unittest.TestCase):
    def test_no_group_overlap_and_stratified(self):
        from p3.probes import eer_threshold, group_folds
        rng = np.random.default_rng(0)
        g = np.repeat(np.arange(40), 6)
        y = np.tile([0, 1, 1], 80)
        folds, k = group_folds(y, g, 42)
        self.assertEqual(k, 5)
        for tr, te in folds:
            self.assertFalse(set(g[tr]) & set(g[te]))
            self.assertEqual(set(y[te]), {0, 1})
        t, e = eer_threshold(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
        self.assertEqual(e, 0.0)
        del rng


class Firewall(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / 'faces_256'
        (self.root / 'casia_fasd').mkdir(parents=True)
        self.sid = C.sha256_text('fixture')
        Image.fromarray(np.zeros((256, 256, 3), np.uint8)).save(self.root / 'casia_fasd' / f'{self.sid}.png')
        self.allow = pd.DataFrame([{'sample_id': self.sid, 'dataset': 'casia_fasd', 'video_id': 'v', 'frame_index': 0,
                                    'subject_id_global': 's', 'subject_id_status': 'X', 'content_group_id': None,
                                    'allocation_group_id': 'g', 'label_binary': 0, 'attack_macro': 'live', 'attack_raw': None,
                                    'split': 'TRAIN', 'm2_status': 'COMPLETE',
                                    'face_png_sha256': C.sha256_file(self.root / 'casia_fasd' / f'{self.sid}.png'),
                                    'face_rel_path': f'casia_fasd/{self.sid}.png'}])

    def tearDown(self):
        self.tmp.cleanup()

    def test_accept_and_reject(self):
        rd = FW.TrainImageReader(self.allow, self.root, Path(self.tmp.name) / 'log.jsonl')
        self.assertEqual(rd.read_uint8(self.sid).shape, (256, 256, 3))
        with self.assertRaises(FW.FirewallViolation):
            rd.read_uint8('unknown')
        with self.assertRaises(FW.FirewallViolation):
            FW.check_external_path(Path(self.tmp.name) / 'x.png', self.allow, self.root)
        a2 = self.allow.copy()
        a2.loc[0, 'face_png_sha256'] = '0' * 64
        with self.assertRaises(FW.FirewallViolation):
            FW.TrainImageReader(a2, self.root, Path(self.tmp.name) / 'l2.jsonl').read_uint8(self.sid)
        self.assertEqual(sum(1 for _ in open(Path(self.tmp.name) / 'log.jsonl')), 2)


class Schema(unittest.TestCase):
    def test_canonical_json_rejects_nan_by_sanitizing(self):
        self.assertEqual(C.canonical_json({'a': float('nan')}), '{"a":"NaN"}')

    def test_atomic_write(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'x.json'
            C.atomic_write_json(p, {'b': 1})
            self.assertEqual(p.read_text().strip(), '{\n  "b": 1\n}')


@unittest.skipUnless(HAVE_TORCH, 'torch/ptwt unavailable')
class Production(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prod = _prod()

    def test_band_mapping_identified(self):
        from p3.mathverify import band_mapping
        m = band_mapping(self.prod)
        self.assertEqual({v['reference_band'] for v in m.values()}, {'A', 'R', 'C', 'D'})
        self.assertTrue(all(v['max_abs_err'] < 1e-6 for v in m.values()))

    def test_teacher_uint8_matches_production(self):
        import torch
        from p3.approx import teacher_uint8_np
        x = np.random.default_rng(5).uniform(-1.2, 1.2, (1, 3, 16, 16))
        a = self.prod['teacher_preprocess'].teacher_uint8(torch.from_numpy(x)).numpy()
        np.testing.assert_array_equal(a, teacher_uint8_np(x))

    def test_features_deterministic_and_dc_invariance(self):
        from p3.features import image_features
        u8 = np.random.default_rng(7).integers(0, 256, (2, 256, 256, 3), dtype=np.uint8)
        f1, a1 = image_features(u8, self.prod)
        f2, a2 = image_features(u8, self.prod)
        for k in f1:
            np.testing.assert_array_equal(np.asarray(f1[k]), np.asarray(f2[k]), err_msg=k)
        self.assertTrue(np.all(f1['HF_ratio_centered'] >= f1['HF_ratio_orig']))
        np.testing.assert_allclose(f1['haar_parseval_orig_rel_err'], 0, atol=1e-5)
        np.testing.assert_allclose(f1['fft_B1_frac'] + f1['fft_B2_frac'] + f1['fft_B3_frac'] + f1['fft_B4_frac'] + f1['fft_corner_frac'], 1, atol=1e-9)
        for b in ('haar', 'db2', 'db4', 'sym4', 'coif1'):
            np.testing.assert_allclose(f1[f'wb_{b}_period_parseval_rel_err'], 0, atol=1e-9)


if __name__ == '__main__':
    unittest.main(verbosity=2)
