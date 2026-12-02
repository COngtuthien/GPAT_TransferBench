"""M11 TEST firewall and authorization gates: negative tests (laptop .venv; no TEST data is ever read).

- The real repository has only the DRAFT TEST authority: every TEST path refuses, and a subprocess audit hook proves
  the refusal happens before any split manifest, M2 manifest, face file, checkpoint or detector root is opened.
- Forged authorities in a temporary copy of the config tree (approved false, DRAFT status, test_evaluation false,
  wrong inventory hash, wrong source hash, symlink) are refused; a correctly formed one is accepted (positive control,
  so the gate is not vacuous) and still cannot read the real TEST rows through a synthetic manifest whose hash differs.
- The low-level split reader returns only the requested split of a SYNTHETIC manifest.
- Output roots: create-only; VAL replay never under the TEST root; TEST only under it.
- Frozen inventory: unknown detectors refuse; the inventory re-derives byte-identically from the verified closure.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gpatbench.downstream import m11_test_runner as RUN  # noqa: E402

PY = sys.executable
SENSITIVE = ("split_v1.parquet", "m2_sample_accounting.parquet", "faces_256", "student20261_gpat_m10_detectors",
             "checkpoint_epoch", "student20261_gpat_m11_test_eval")


def make_repo_copy(tmp: Path) -> Path:
    """Config-only copy: the inventory, the DRAFT and every evaluator source file (no data, no manifests)."""
    repo = tmp / "repo"
    for rel in [RUN.INPUTS, RUN.AUTHORITY_DRAFT, RUN.OWNER_RULINGS, *RUN.EVALUATOR_CODE_FILES, "gpatbench/__init__.py",
                "gpatbench/downstream/__init__.py"]:
        src = ROOT / rel
        if src.is_file():
            (repo / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, repo / rel)
    return repo


def active_record(repo: Path, **over) -> dict:
    rec = {"record": "M11_PREVIOUS_WORK_TEST_EVALUATION_AUTHORITY", "status": "OWNER_APPROVED_ACTIVE",
           "approved": True, "authorizes": {"test_evaluation": True}, "output_root": RUN.TEST_OUTPUT_ROOT,
           "bindings": {"evaluation_inputs": {"path": RUN.INPUTS, "sha256": RUN.sha_file(repo / RUN.INPUTS)},
                        "owner_rulings": {"path": RUN.OWNER_RULINGS, "sha256": RUN.sha_file(repo / RUN.OWNER_RULINGS)},
                        "evaluator_source": {"code_sha256": RUN.code_sha256(repo)}}}
    rec.update(over)
    return rec


class RealRepositoryIsSealed(unittest.TestCase):
    def test_active_authority_absent_or_exactly_the_r9_activation_of_the_final_draft(self):
        """Before R9: no ACTIVE file and the gate refuses. After R9: the ACTIVE file equals the qualified FINAL_DRAFT
        except the permitted activation fields (tools/m11_activate_authority.py --check)."""
        if not (ROOT / RUN.AUTHORITY_ACTIVE).exists():
            with self.assertRaises(RUN.TestAuthorityError):
                RUN.load_active_authority(ROOT)
            return
        out = subprocess.run([PY, str(ROOT / "tools/m11_activate_authority.py"), "--check"], capture_output=True,
                             text=True)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        d = json.loads((ROOT / RUN.AUTHORITY_ACTIVE).read_text())
        self.assertEqual({k for k, v in d["authorizes"].items() if v},
                         {"test_evaluation", "test_manifest_read", "test_inference"})

    def test_draft_is_inactive(self):
        for p in (RUN.AUTHORITY_DRAFT, RUN.AUTHORITY_FINAL_DRAFT):
            d = json.loads((ROOT / p).read_text())
            self.assertNotEqual(d["status"], "OWNER_APPROVED_ACTIVE", p)
            self.assertIs(d["approved"], False, p)
            self.assertTrue(all(v is False for v in d["authorizes"].values()), p)

    def test_rulings_record_does_not_activate_test(self):
        d = json.loads((ROOT / RUN.OWNER_RULINGS).read_text())
        self.assertEqual(d["rulings"]["R9_activation"], "NOT_ACTIVE")
        self.assertIs(d["authorizes"]["test_access"], False)
        self.assertIs(d["authorizes"]["test_inference"], False)
        self.assertIs(d["authorizes"]["activate_r9"], False)

    def test_test_reader_needs_authority_object(self):
        for fake in (None, {}, {"status": "OWNER_APPROVED_ACTIVE"}, object()):
            with self.assertRaises(RUN.TestAuthorityError):
                RUN.read_test_population(ROOT, fake)
        with self.assertRaises(RUN.TestAuthorityError):
            RUN.ActiveTestAuthority(object(), record={}, sha256="", inputs={}, inputs_sha256="")

    def _audited(self, code: str) -> dict:
        """Run `code` in a fresh interpreter with an audit hook recording every open/listing; return its report."""
        prog = ("import sys, json\n"
                f"sys.path.insert(0, {str(ROOT)!r})\n"
                "seen = []\n"
                "def hook(ev, args):\n"
                "    if ev in ('open', 'os.listdir', 'os.scandir') and args and isinstance(args[0], (str, bytes)):\n"
                "        seen.append(str(args[0]))\n"
                "sys.addaudithook(hook)\n"
                "rc = None\n"
                f"{code}\n"
                "print('@@' + json.dumps({'rc': rc, 'seen': seen}))\n")
        out = subprocess.run([PY, "-c", prog], capture_output=True, text=True, cwd=tempfile.gettempdir())
        line = [l for l in out.stdout.splitlines() if l.startswith("@@")]
        self.assertTrue(line, out.stderr[-2000:])
        return {"stdout": out.stdout, **json.loads(line[-1][2:])}

    def test_cli_test_mode_refuses_before_any_data_access(self):
        # always against a config-only copy WITHOUT an active authority: this test must never be able to start a
        # real TEST evaluation, even after R9 activation of the repository
        cfg = make_repo_copy(Path(tempfile.mkdtemp()))
        for g, s in (("E00", 42), ("E06b", 2026)):
            r = self._audited("sys.argv = ['run_m11_test_eval.py']\n"
                              "import importlib.util\n"
                              f"spec = importlib.util.spec_from_file_location('t', {str(ROOT / 'tools/run_m11_test_eval.py')!r})\n"
                              "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
                              f"rc = m.main(['--mode', 'test', '--group', '{g}', '--seed', '{s}', "
                              "'--runtime-root', '/home/student20261/workdir/GPAT_TransferBench_runtime'], "
                              f"repo=__import__('pathlib').Path({str(cfg)!r}))")
            self.assertEqual(r["rc"], 3)
            self.assertIn('"status": "REFUSED"', r["stdout"])
            touched = [p for p in r["seen"] if any(k in p for k in SENSITIVE)]
            self.assertEqual(touched, [], touched)
            self.assertNotIn("torch", " ".join(r["seen"]))                  # refused before torch is even imported

    def test_report_test_mode_refuses_before_any_data_access(self):
        out = Path(tempfile.mkdtemp()) / "never_created"
        cfg = make_repo_copy(Path(tempfile.mkdtemp()))
        r = self._audited("import importlib.util\n"
                          f"spec = importlib.util.spec_from_file_location('r', {str(ROOT / 'tools/m11_test_report.py')!r})\n"
                          "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
                          f"rc = m.main(['--split', 'TEST', '--out', {str(out)!r}], "
                          f"repo=__import__('pathlib').Path({str(cfg)!r}))")
        self.assertEqual(r["rc"], 3)
        self.assertFalse(out.exists())
        self.assertEqual([p for p in r["seen"] if any(k in p for k in SENSITIVE)], [])

    def test_test_mode_rejects_out_dir_override_and_val_replay_needs_out_dir(self):
        sys.path.insert(0, str(ROOT / "tools"))
        import run_m11_test_eval as CLI
        cfg = make_repo_copy(Path(tempfile.mkdtemp()))                      # never the (possibly active) repository
        self.assertEqual(CLI.main(["--mode", "test", "--group", "E00", "--seed", "42", "--runtime-root", "/x"],
                                  repo=cfg), 3)
        self.assertEqual(CLI.main(["--mode", "val-replay", "--group", "E00", "--seed", "42", "--runtime-root", "/x"]), 3)
        self.assertEqual(CLI.main(["--mode", "val-replay", "--group", "E07a", "--seed", "42", "--runtime-root", "/x",
                                   "--out-dir", str(Path(tempfile.mkdtemp()) / "o")]), 3)


class ForgedAuthorities(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.repo = make_repo_copy(self.tmp)
        self.p = self.repo / RUN.AUTHORITY_ACTIVE

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def write(self, rec):
        self.p.write_text(json.dumps(rec))

    def test_positive_control_and_refusals(self):
        self.write(active_record(self.repo))
        auth = RUN.load_active_authority(self.repo)                          # well-formed authority is accepted
        self.assertIsInstance(auth, RUN.ActiveTestAuthority)
        # ... but the synthetic repo has no real manifest, and a fake manifest fails the frozen hash before parsing
        (self.repo / "manifests").mkdir()
        (self.repo / RUN.SPLIT_MANIFEST).write_bytes(b"not the frozen manifest")
        with self.assertRaises(RUN.EvaluatorIntegrityError):
            RUN.read_test_population(self.repo, auth)
        no_rulings = active_record(self.repo)
        del no_rulings["bindings"]["owner_rulings"]
        wrong_rulings = active_record(self.repo)
        wrong_rulings["bindings"]["owner_rulings"]["sha256"] = "0" * 64
        bad = [no_rulings, wrong_rulings, dict(active_record(self.repo), approved=False),
               dict(active_record(self.repo), status="DRAFT_NOT_ACTIVE"),
               dict(active_record(self.repo), status="OWNER_APPROVED"),
               dict(active_record(self.repo), authorizes={"test_evaluation": False}),
               dict(active_record(self.repo), record="M10_RESNET18_SCIENCE_LAUNCH_AUTHORITY"),
               dict(active_record(self.repo), bindings={"evaluation_inputs": {"sha256": "0" * 64},
                                                        "evaluator_source": {"code_sha256": RUN.code_sha256(self.repo)}})]
        for rec in bad:
            self.write(rec)
            with self.assertRaises(RUN.TestAuthorityError, msg=str(rec)[:120]):
                RUN.load_active_authority(self.repo)
        self.p.write_text("{not json")
        with self.assertRaises(RUN.TestAuthorityError):
            RUN.load_active_authority(self.repo)

    def test_source_change_after_authorization_refused(self):
        self.write(active_record(self.repo))
        RUN.load_active_authority(self.repo)
        f = self.repo / "gpatbench/downstream/m11_evaluation.py"
        f.write_text(f.read_text() + "\n# edited after authorization\n")
        with self.assertRaises(RUN.TestAuthorityError):
            RUN.load_active_authority(self.repo)

    def test_rulings_change_after_authorization_refused(self):
        self.write(active_record(self.repo))
        rp = self.repo / RUN.OWNER_RULINGS
        d = json.loads(rp.read_text())
        d["rulings"]["R3_eer_without_sign_change"] = "B_ADD_CANDIDATE_ABOVE_ONE"
        rp.write_text(json.dumps(d))
        with self.assertRaises(RUN.TestAuthorityError):
            RUN.load_active_authority(self.repo)

    def test_inventory_change_after_authorization_refused(self):
        self.write(active_record(self.repo))
        inv = self.repo / RUN.INPUTS
        d = json.loads(inv.read_text())
        d["runs"][0]["frozen_val_threshold_hex"] = (0.5).hex()               # a changed threshold
        inv.write_text(json.dumps(d))
        with self.assertRaises(RUN.TestAuthorityError):
            RUN.load_active_authority(self.repo)

    def test_symlinked_authority_refused(self):
        real = self.tmp / "elsewhere.yaml"
        real.write_text(json.dumps(active_record(self.repo)))
        self.p.symlink_to(real)
        with self.assertRaises(RUN.TestAuthorityError):
            RUN.load_active_authority(self.repo)


class SyntheticSplitReader(unittest.TestCase):
    def test_reader_returns_only_requested_split_and_checks_hash(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        tmp = Path(tempfile.mkdtemp())
        rows = [{"sample_id": f"s{i}", "dataset": "casia_fasd", "subject_id_global": "x", "video_id": f"v{i}",
                 "frame_index": 0, "label_binary": i % 2, "attack_raw": None, "attack_macro": "live" if i % 2 == 0
                 else "print", "content_group_id": None, "split": sp} for i, sp in enumerate(["TRAIN", "VAL", "TEST", "TEST", "VAL"])]
        p = tmp / "synthetic_split.parquet"
        pq.write_table(pa.Table.from_pylist(rows), p)
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        got = RUN.read_split_rows(p, h, "TEST")
        self.assertEqual(sorted(r["sample_id"] for r in got), ["s2", "s3"])
        self.assertEqual({r["split"] for r in RUN.read_split_rows(p, h, "VAL")}, {"VAL"})
        with self.assertRaises(RUN.EvaluatorIntegrityError):
            RUN.read_split_rows(p, "0" * 64, "TEST")
        shutil.rmtree(tmp)


class OutputRoots(unittest.TestCase):
    def test_create_only_and_root_separation(self):
        tmp = Path(tempfile.mkdtemp())
        d = RUN.create_output_dir(tmp / "E00" / "seed_42", RUN.MODE_VAL_REPLAY)
        self.assertEqual(os.stat(d).st_mode & 0o777, 0o700)
        with self.assertRaises(FileExistsError):
            RUN.create_output_dir(tmp / "E00" / "seed_42", RUN.MODE_VAL_REPLAY)  # one evaluation per detector
        with self.assertRaises(RUN.EvaluatorIntegrityError):
            RUN.create_output_dir(Path(RUN.TEST_OUTPUT_ROOT) / "E00" / "seed_42", RUN.MODE_VAL_REPLAY)
        with self.assertRaises(RUN.EvaluatorIntegrityError):
            RUN.create_output_dir(tmp / "x", RUN.MODE_TEST)
        self.assertFalse(Path(RUN.TEST_OUTPUT_ROOT).exists())
        shutil.rmtree(tmp)


class FrozenInventory(unittest.TestCase):
    def test_resolve_run(self):
        inv = RUN.load_inputs(ROOT)
        r = RUN.resolve_run(inv, "E06b", 1337)
        self.assertEqual((r["track_id"], r["selected_epoch"]), ("B_NATIVE_FULL_SECONDARY", 7))
        for g, s in (("E06a", 42), ("E07b", 42), ("E00", 7), ("GPAT-B0", 42), ("e00", 42)):
            with self.assertRaises(RUN.EvaluatorIntegrityError):
                RUN.resolve_run(inv, g, s)

    def test_inventory_rederives_identically(self):
        out = subprocess.run([PY, str(ROOT / "tools/m11_freeze_evaluation_inputs.py"), "--check"], capture_output=True,
                             text=True)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("IDENTICAL", out.stdout)

    def test_inventory_matches_closure(self):
        inv = RUN.load_inputs(ROOT)
        cl = json.loads((ROOT / "outputs/audit/M10_TRAIN_VAL_MATRIX_CLOSURE.json").read_text())
        a = {(r["group"], r["detector_seed"]): (r["checkpoint_file_sha256"], r["frozen_val_threshold_hex"],
                                                r["selected_epoch"], r["track_id"]) for r in inv["runs"]}
        b = {(r["group"], r["seed"]): (r["checkpoint_file_sha256"], r["frozen_val_threshold_hex"], r["selected_epoch"],
                                       r["track_id"]) for r in cl["runs"]}
        self.assertEqual(a, b)
        self.assertEqual(len(a), 24)
        self.assertEqual(inv["method_and_track_labels"]["separate_secondary_track"].keys(), {"E06b"})
        self.assertIn("RAW-MATCHED", inv["reporting_view"]["primary"])


if __name__ == "__main__":
    unittest.main()
