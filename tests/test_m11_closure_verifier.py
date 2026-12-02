"""M11 independent M10-closure verifier: its metric core agrees with the frozen implementation, it verifies the
committed evidence, and it detects injected inconsistencies (laptop .venv: pyarrow; VAL evidence only)."""
import importlib.util
import json
import random
import shutil
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gpatbench.downstream import m10_selection as S10, metrics as M  # noqa: E402

_spec = importlib.util.spec_from_file_location("cv", ROOT / "tools/m11_m10_closure_verifier.py")
CV = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CV)
COLLECT = ROOT / "outputs/audit/M11_PREP/host/m10_closure_collect.json"


class MetricCoreAgreesWithFrozen(unittest.TestCase):
    def test_threshold_and_auc_random_with_ties(self):
        rng = random.Random(11)
        for _ in range(300):
            n = rng.randint(2, 30)
            y = [rng.randint(0, 1) for _ in range(n)]
            if 0 not in y or 1 not in y:
                continue
            grid = rng.choice([[i / 8 for i in range(9)], [rng.random() for _ in range(5)], [0.5]])
            s = [rng.choice(grid) for _ in range(n)]
            t, acer, _ = CV.sweep_threshold(y, s)
            ref = S10.select_threshold_o2(y, s)
            self.assertEqual((t, acer), (ref["threshold"], ref["val_acer"]))
            self.assertEqual(CV.rank_auc(y, s), M.auc(y, s))

    def test_o2_tie_cases(self):
        for y, s in (([0, 1], [0.5, 0.5]), ([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]), ([0, 1, 1, 0], [0.025, 0.975, 0.975, 0.025])):
            t, acer, _ = CV.sweep_threshold(y, s)
            self.assertEqual(t, S10.select_threshold_o2(y, s)["threshold"])

    def test_sigmoid_identical(self):
        for z in (-40.0, -3.25, 0.0, 1e-8, 7.5, 36.0, 40.0):
            self.assertEqual(CV.sigmoid(z), M.sigmoid(z))


@unittest.skipUnless(COLLECT.is_file(), "host collect not present")
class VerifierOnCommittedEvidence(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def build(self, collected):
        rc = CV.build(ROOT, collected, str(self.tmp / "V"))
        return rc, json.loads((self.tmp / "V.json").read_text())

    def test_verified(self):
        rc, rec = self.build(COLLECT)
        self.assertEqual((rc, rec["status"], rec["runs_verified"]), (0, "M10_CLOSURE_INDEPENDENTLY_VERIFIED", 24))

    def test_detects_checkpoint_hash_change(self):
        C = json.loads(COLLECT.read_text())
        lst = C["runs"]["E03|1337"]["listing"].splitlines()
        i = next(k for k, l in enumerate(lst) if l.endswith(".pt"))
        lst[i] = "0" * 64 + lst[i][64:]
        C["runs"]["E03|1337"]["listing"] = "\n".join(lst) + "\n"
        p = self.tmp / "c.json"
        p.write_text(json.dumps(C))
        rc, rec = self.build(p)
        self.assertEqual(rc, 1)
        self.assertEqual(rec["status"], "M10_CLOSURE_INCONSISTENT")
        bad = next(r for r in rec["runs"] if (r["group"], r["seed"]) == ("E03", 1337))
        self.assertIn("checkpoint_sha256_consistent", bad["failed"])
        self.assertIn("run_root_unchanged_since_closure", bad["failed"])
        self.assertEqual(rec["runs_verified"], 23)

    def test_detects_epoch_metric_change(self):
        C = json.loads(COLLECT.read_text())
        C["runs"]["E05|42"]["epochs_rescored"]["3"]["acer"] = str(Fraction(1, 7))
        p = self.tmp / "c.json"
        p.write_text(json.dumps(C))
        rc, rec = self.build(p)
        bad = next(r for r in rec["runs"] if (r["group"], r["seed"]) == ("E05", 42))
        self.assertEqual(bad["failed"], ["all_40_val_prediction_files_rescored"])
        self.assertEqual(bad["epochs_not_rescored"], [3])

    def test_detects_missing_run(self):
        C = json.loads(COLLECT.read_text())
        del C["runs"]["E06b|2026"]
        p = self.tmp / "c.json"
        p.write_text(json.dumps(C))
        rc, rec = self.build(p)
        self.assertFalse(rec["global_gates"]["host_collect_24_runs"])
        self.assertEqual(rec["status"], "M10_CLOSURE_INCONSISTENT")


if __name__ == "__main__":
    unittest.main()
