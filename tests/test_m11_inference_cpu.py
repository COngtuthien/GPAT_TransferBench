"""M11 evaluator inference/I-O path on CPU with SYNTHETIC faces and a randomly initialized checkpoint (needs torch;
skipped in the laptop .venv; run under gpat-m7-cpu or gpat-m8-downstream). No real data, no TEST."""
import hashlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import torch  # noqa: F401
    import torchvision  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


@unittest.skipUnless(HAVE_TORCH, "torch not installed in this environment")
class InferencePath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        import torch
        import torchvision
        from PIL import Image
        from gpatbench.downstream import m10_launcher as L, m11_test_runner as RUN, resnet_runner as R
        from gpatbench.downstream import science_runner as SR
        cls.RUN, cls.R, cls.SR, cls.L = RUN, R, SR, L
        cls.tmp = Path(tempfile.mkdtemp())
        torch.manual_seed(0)
        m = torchvision.models.resnet18(weights=None)
        m.fc = torch.nn.Linear(512, 1)
        state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        cls.ckpt = cls.tmp / "checkpoint_epoch07.pt"
        torch.save(state, cls.ckpt)
        cls.file_sha = hashlib.sha256(cls.ckpt.read_bytes()).hexdigest()
        cls.state_sha = R.state_sha256(state)
        rng = np.random.default_rng(1)
        cls.faces = cls.tmp / "faces_256"
        frames = []
        for i in range(10):
            ds = ("casia_fasd", "msu_mfsd", "siwmv2")[i % 3]
            sid = f"{i:04d}" + "a" * 60
            (cls.faces / ds).mkdir(parents=True, exist_ok=True)
            buf = io.BytesIO()
            Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8), "RGB").save(buf, format="PNG")
            (cls.faces / ds / f"{sid}.png").write_bytes(buf.getvalue())
            y = i % 2
            frames.append({"sample_id": sid, "dataset": ds, "subject_id_global": None if ds == "siwmv2" else f"{ds}::1",
                           "video_id": f"v{i // 2}", "frame_index": i, "y_true": y, "attack_raw": None,
                           "attack_macro": "live" if y == 0 else "print", "face_rel_path": f"{ds}/{sid}.png",
                           "content_group_id": f"cg{i}" if ds == "siwmv2" else None,
                           "face_sha256": hashlib.sha256(buf.getvalue()).hexdigest()})
        cls.frames = sorted(frames, key=lambda f: f["sample_id"])
        cls.policy = SR.POLICIES["CPU_FP32_DETERMINISTIC"]
        SR.configure(cls.policy, threads=2)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def model(self):
        return self.RUN.load_detector(self.ckpt, self.file_sha, self.state_sha)

    def test_checkpoint_verification(self):
        self.assertFalse(self.model().training)
        bad = self.tmp / "corrupt.pt"
        b = bytearray(self.ckpt.read_bytes())
        b[len(b) // 2] ^= 0x01
        bad.write_bytes(bytes(b))
        with self.assertRaises(self.RUN.EvaluatorIntegrityError):
            self.RUN.load_detector(bad, self.file_sha, self.state_sha)
        with self.assertRaises(self.RUN.EvaluatorIntegrityError):
            self.RUN.load_detector(self.ckpt, self.file_sha, "0" * 64)                     # wrong state hash
        link = self.tmp / "link.pt"
        link.symlink_to(self.ckpt)
        with self.assertRaises(self.RUN.EvaluatorIntegrityError):
            self.RUN.load_detector(link, self.file_sha, self.state_sha)
        with self.assertRaises(self.RUN.EvaluatorIntegrityError):
            self.RUN.load_detector(self.tmp / "missing.pt", self.file_sha, self.state_sha)

    def test_scores_equal_direct_forward_and_are_order_safe(self):
        import torch
        reader = self.L.VerifiedReader(self.faces)
        load = lambda f: reader.read(f["face_rel_path"], f["face_sha256"])           # noqa: E731
        model = self.model()
        a = self.RUN.score_frames(model, self.frames, load, self.policy, workers=0)
        b = self.RUN.score_frames(model, self.frames, load, self.policy, workers=4)
        self.assertEqual([x["logit_hex"] for x in a], [x["logit_hex"] for x in b])   # thread pool changes nothing
        with torch.no_grad():
            x = torch.stack([self.R.eval_transform(load(f)) for f in self.frames])
            direct = model(x).squeeze(1).float().tolist()
        self.assertEqual([x["logit_hex"] for x in a], [float(z).hex() for z in direct])
        self.assertTrue(all(self.R.M.sigmoid(float.fromhex(x["logit_hex"])) == x["p_frame"] for x in a))
        self.assertEqual(reader.summary()["atime_changed_files"], 0)
        with self.assertRaises(self.RUN.EvaluatorIntegrityError):
            self.RUN.score_frames(model, list(reversed(self.frames)), load, self.policy, workers=0)

    def test_end_to_end_outputs_are_create_only(self):
        import pyarrow.parquet as pq
        reader = self.L.VerifiedReader(self.faces)
        inputs = self.RUN.load_inputs(ROOT)
        run = {"group": "E00", "detector_seed": 42, "track_id": "binary", "checkpoint_file_sha256": self.file_sha,
               "checkpoint_state_sha256": self.state_sha, "frozen_val_threshold_hex": (0.5).hex(),
               "frozen_val_threshold": 0.5, "selected_epoch": 7, "run_id": "synthetic"}
        vids = {}
        for f in self.frames:
            vids.setdefault((f["dataset"], f["video_id"]), []).append(f)
        counts = {ds: {"frames": sum(len(v) for k, v in vids.items() if k[0] == ds),
                       "videos": sum(1 for k in vids if k[0] == ds),
                       "live_videos": sum(1 for k, v in vids.items() if k[0] == ds and v[0]["y_true"] == 0),
                       "spoof_videos": sum(1 for k, v in vids.items() if k[0] == ds and v[0]["y_true"] == 1)}
                  for ds in ("casia_fasd", "msu_mfsd", "siwmv2")}
        out = self.RUN.create_output_dir(self.tmp / "out" / "E00" / "seed_42", self.RUN.MODE_VAL_REPLAY)
        res = self.RUN.evaluate_detector(
            repo=ROOT, run=run, population={"frames": self.frames, "split": "VAL", "expected_counts": counts},
            model=self.model(), load=lambda f: reader.read(f["face_rel_path"], f["face_sha256"]), policy=self.policy,
            mode=self.RUN.MODE_VAL_REPLAY, out_dir=out, inputs=inputs, provenance={"note": "synthetic"}, workers=2)
        self.assertIn(res["status"], ("COMPLETE", "FAIL_CLOSED_INCOMPLETE"))
        for n in ("scores.parquet", "predictions.parquet", "evaluation.json", "provenance.json"):
            self.assertTrue((out / n).is_file(), n)
        prov = json.loads((out / "provenance.json").read_text())
        self.assertEqual(prov["scores_sha256"], hashlib.sha256((out / "scores.parquet").read_bytes()).hexdigest())
        pr = pq.read_table(out / "predictions.parquet").to_pylist()
        self.assertEqual({r["label"] for r in pr}, {"VAL_REPLAY_QUALIFICATION_NON_SCIENTIFIC"})
        self.assertEqual({r["threshold_hex"] for r in pr}, {(0.5).hex()})
        with self.assertRaises(Exception):                                       # no second evaluation into it
            self.RUN.evaluate_detector(
                repo=ROOT, run=run, population={"frames": self.frames, "split": "VAL", "expected_counts": counts},
                model=self.model(), load=lambda f: reader.read(f["face_rel_path"], f["face_sha256"]),
                policy=self.policy, mode=self.RUN.MODE_VAL_REPLAY, out_dir=out, inputs=inputs, provenance={})


if __name__ == "__main__":
    unittest.main()
