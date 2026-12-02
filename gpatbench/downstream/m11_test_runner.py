"""M11 previous-work TEST evaluator -- I/O stage: authority gate, gated TEST reader, checkpoint verification, frozen
inference, create-only outputs.

TEST access is possible only through `read_test_population`, which accepts only an ActiveTestAuthority object; that
object is constructed only by `load_active_authority`, which refuses unless the ACTIVE authority file exists with status
OWNER_APPROVED_ACTIVE, approved true, authorizes.test_evaluation true, and binds (by SHA256) the frozen input inventory
and every evaluator source file as they are on disk. In this repository only the DRAFT exists, so every TEST path
refuses before any TEST manifest, face file or checkpoint is opened.

Inference is the frozen VAL inference, unchanged: the selected checkpoint (file SHA256 verified on the exact bytes that
are then deserialized, state SHA256 verified after weights_only load) loaded strictly into torchvision ResNet-18 with
fc = Linear(512, 1); frames in ascending sample_id order, batches of 64, D2 eval transform (resnet_runner.eval_transform:
bicubic 256 -> 224, ImageNet normalization) through science_runner._predict under the O1 policy (CUDA autocast float16,
logits.float(), p_frame = sigmoid in float64), faces read by m10_launcher.VerifiedReader (O_NOATIME, M2 SHA256 checked
before decoding). The frozen VAL threshold from the inventory is applied once; nothing is fitted.

Modes:
  SCIENTIFIC_TEST           requires the ACTIVE authority; reads TEST only; writes to <authority output root>/<G>/seed_<S>
                            (create-only: an existing directory refuses, so one evaluation per frozen detector).
  VAL_REPLAY_QUALIFICATION  needs no TEST authority; reads VAL only (the population the M10 runs scored); writes to a
                            scratch directory outside the TEST output root; used to prove the TEST path reproduces the
                            committed VAL logits bit for bit with the frozen checkpoints.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path

from . import m11_evaluation as E

AUTHORITY_ACTIVE = "configs/amendments/m11_previous_work_test_evaluation_authority.yaml"
AUTHORITY_DRAFT = "configs/amendments/m11_previous_work_test_evaluation_authority.DRAFT.yaml"
AUTHORITY_FINAL_DRAFT = "configs/amendments/m11_previous_work_test_evaluation_authority.FINAL_DRAFT.yaml"
OWNER_RULINGS = "configs/amendments/m11_test_owner_rulings.yaml"
INPUTS = "configs/amendments/m11_previous_work_test_evaluation_inputs.yaml"
SPLIT_MANIFEST = "manifests/split_v1.parquet"
M2_PATH = "manifests/m2_sample_accounting.parquet"
SPLIT_COUNTS = "outputs/audit/M3_SPLIT_COUNTS.csv"
ATTACK_MAP = "configs/frozen/attack_map_v1.yaml"
TEST_OUTPUT_ROOT = "/media/ext_data/student20261_gpat_m11_test_eval"
EVALUATOR_CODE_FILES = (
    "gpatbench/downstream/m11_evaluation.py", "gpatbench/downstream/m11_reporting.py",
    "gpatbench/downstream/m11_plots.py", "gpatbench/downstream/m11_test_runner.py", "tools/run_m11_test_eval.py",
    "gpatbench/downstream/m11_bootstrap.py",
    "tools/m11_test_report.py",
    "gpatbench/downstream/metrics.py", "gpatbench/downstream/plots.py", "gpatbench/downstream/resnet_runner.py",
    "gpatbench/downstream/science_runner.py", "gpatbench/downstream/m10_selection.py",
    "gpatbench/downstream/m10_launcher.py", "gpatbench/downstream/science_inputs.py",
    "gpatbench/downstream/firewall.py", "gpatbench/downstream/audit_hook.py")
MODE_TEST = "SCIENTIFIC_TEST"
MODE_VAL_REPLAY = "VAL_REPLAY_QUALIFICATION"
FRAME_COLUMNS = ("sample_id", "dataset", "subject_id_global", "video_id", "frame_index", "label_binary", "attack_raw",
                 "attack_macro", "content_group_id", "split")
_TOKEN = object()


class TestAuthorityError(PermissionError):
    __test__ = False


class EvaluatorIntegrityError(RuntimeError):
    pass


def sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def code_sha256(repo) -> dict:
    return {f: sha_file(Path(repo) / f) for f in EVALUATOR_CODE_FILES}


# ----------------------------------------------------------------------------------------------- authority gate
class ActiveTestAuthority:
    """Proof that an OWNER_APPROVED_ACTIVE TEST authority was loaded and verified. Not constructible elsewhere."""

    def __init__(self, token, *, record: dict, sha256: str, inputs: dict, inputs_sha256: str):
        if token is not _TOKEN:
            raise TestAuthorityError("ActiveTestAuthority can only be created by load_active_authority")
        self.record, self.sha256, self.inputs, self.inputs_sha256 = record, sha256, inputs, inputs_sha256


def load_active_authority(repo) -> ActiveTestAuthority:
    """Refuses (TestAuthorityError) unless the ACTIVE M11 TEST authority exists, is owner-approved and active, and
    binds the frozen inventory and the evaluator source exactly as on disk. Reads only repo config files."""
    repo = Path(repo)
    p = repo / AUTHORITY_ACTIVE
    if not p.is_file() or p.is_symlink():
        raise TestAuthorityError(f"no active TEST evaluation authority at {AUTHORITY_ACTIVE} (only a DRAFT may exist): "
                                 "TEST access refused")
    raw = p.read_bytes()
    try:
        d = json.loads(raw)
    except ValueError as e:
        raise TestAuthorityError(f"TEST authority is not valid JSON: {e}") from None
    if d.get("record") != "M11_PREVIOUS_WORK_TEST_EVALUATION_AUTHORITY" or d.get("status") != "OWNER_APPROVED_ACTIVE" \
            or d.get("approved") is not True or (d.get("authorizes") or {}).get("test_evaluation") is not True:
        raise TestAuthorityError("TEST authority is not OWNER_APPROVED_ACTIVE with authorizes.test_evaluation = true")
    b = d.get("bindings") or {}
    inp = repo / INPUTS
    inputs_sha = sha_file(inp) if inp.is_file() else None
    if (b.get("evaluation_inputs") or {}).get("sha256") != inputs_sha:
        raise TestAuthorityError("TEST authority does not bind the frozen evaluation-input inventory on disk")
    want = (b.get("evaluator_source") or {}).get("code_sha256") or {}
    have = code_sha256(repo)
    if want != have:
        diff = sorted(k for k in set(want) | set(have) if want.get(k) != have.get(k))
        raise TestAuthorityError(f"evaluator source differs from the qualified source bound by the authority: {diff}")
    rp = repo / OWNER_RULINGS
    rul = json.loads(rp.read_text()) if rp.is_file() else {}
    if (b.get("owner_rulings") or {}).get("sha256") != (sha_file(rp) if rp.is_file() else None) \
            or rul.get("status") != "OWNER_APPROVED" or rul.get("approved") is not True:
        raise TestAuthorityError("TEST authority does not bind the owner-approved M11 rulings on disk")
    inputs = json.loads(inp.read_text())
    if inputs.get("status") != "FROZEN_EVALUATION_INPUT_INVENTORY" or len(inputs.get("runs", [])) != 24:
        raise TestAuthorityError("evaluation-input inventory is not the frozen 24-run inventory")
    return ActiveTestAuthority(_TOKEN, record=d, sha256=hashlib.sha256(raw).hexdigest(), inputs=inputs,
                               inputs_sha256=inputs_sha)


def load_inputs(repo) -> dict:
    d = json.loads((Path(repo) / INPUTS).read_text())
    if d.get("status") != "FROZEN_EVALUATION_INPUT_INVENTORY" or len(d.get("runs", [])) != 24:
        raise EvaluatorIntegrityError("evaluation-input inventory is not the frozen 24-run inventory")
    return d


def resolve_run(inputs: dict, group: str, seed: int) -> dict:
    m = [r for r in inputs["runs"] if r["group"] == group and r["detector_seed"] == seed]
    if len(m) != 1:
        raise EvaluatorIntegrityError(f"({group}, {seed}) is not one of the 24 frozen detectors")
    r = m[0]
    if float.fromhex(r["frozen_val_threshold_hex"]) != r["frozen_val_threshold"]:
        raise EvaluatorIntegrityError("frozen threshold float/hex disagree")
    if r["track_id"] != inputs["method_and_track_labels"]["mapping"][group]:
        raise EvaluatorIntegrityError("track label differs from the frozen O7 mapping")
    return r


# --------------------------------------------------------------------------------------------- populations
def read_split_rows(manifest: Path, expected_sha256: str, split: str) -> list[dict]:
    """Rows of one split of a split manifest, hash-checked before parsing; other splits removed by the reader's row
    filter. Low-level: callers decide which split they are authorized to read."""
    import pyarrow.parquet as pq
    if sha_file(manifest) != expected_sha256:
        raise EvaluatorIntegrityError("split manifest SHA256 differs from the frozen value")
    rows = pq.read_table(manifest, columns=list(FRAME_COLUMNS), filters=[("split", "==", split)]).to_pylist()
    if {r["split"] for r in rows} != {split}:
        raise EvaluatorIntegrityError(f"row filter returned splits {sorted({r['split'] for r in rows})}")
    return rows


def expected_counts(repo, split: str, expected_sha256: str) -> dict:
    p = Path(repo) / SPLIT_COUNTS
    if sha_file(p) != expected_sha256:
        raise EvaluatorIntegrityError("M3 split counts differ from the frozen value")
    out = {}
    for r in csv.DictReader(io.StringIO(p.read_text())):
        if r["split"] == split:
            out[r["dataset"]] = {"videos": int(r["canonical_videos"]), "frames": int(r["usable_samples"]),
                                 "live_videos": int(r["live_videos"]), "spoof_videos": int(r["spoof_videos"])}
    if sorted(out) != sorted(E.DATASETS):
        raise EvaluatorIntegrityError(f"M3 split counts lack datasets for {split}")
    return out


def _frames_with_faces(repo, rows, m2_sha256: str) -> list[dict]:
    import pyarrow.parquet as pq
    p = Path(repo) / M2_PATH
    if sha_file(p) != m2_sha256:
        raise EvaluatorIntegrityError("M2 accounting SHA256 differs from the frozen value")
    ids = sorted(r["sample_id"] for r in rows)
    m2 = {r["sample_id"]: r for r in pq.read_table(p, columns=["sample_id", "face_png_sha256", "final_status", "dataset"],
                                                    filters=[("sample_id", "in", ids)]).to_pylist()}
    frames = []
    for r in sorted(rows, key=lambda x: x["sample_id"]):
        a = m2.get(r["sample_id"])
        if a is None or a["final_status"] != "COMPLETE" or a["dataset"] != r["dataset"] or not a["face_png_sha256"]:
            raise EvaluatorIntegrityError(f"{r['sample_id']} has no COMPLETE M2 face")
        frames.append({"sample_id": r["sample_id"], "dataset": r["dataset"], "subject_id_global": r["subject_id_global"],
                       "video_id": r["video_id"], "frame_index": r["frame_index"], "y_true": int(r["label_binary"]),
                       "attack_raw": r["attack_raw"], "attack_macro": r["attack_macro"],
                       "content_group_id": r["content_group_id"],
                       "face_rel_path": f"{r['dataset']}/{r['sample_id']}.png", "face_sha256": a["face_png_sha256"]})
    return frames


def read_test_population(repo, authority: ActiveTestAuthority) -> dict:
    """The only TEST reader. Requires a verified ActiveTestAuthority."""
    if not isinstance(authority, ActiveTestAuthority):
        raise TestAuthorityError("TEST population requested without an active TEST authority")
    ds = authority.inputs["dataset_split_authority"]
    rows = read_split_rows(Path(repo) / SPLIT_MANIFEST, ds["split_v1_sha256"], "TEST")
    frames = _frames_with_faces(repo, rows, ds["m2_accounting_sha256"])
    return {"frames": frames, "split": "TEST",
            "expected_counts": expected_counts(repo, "TEST", ds["m3_split_counts"]["sha256"])}


def read_val_population(repo, inputs: dict) -> dict:
    """VAL only, through the frozen M10 population builder (TEST rows removed by its row filter)."""
    from . import firewall, science_inputs as SI
    pops = SI.build_populations(repo)
    ds = inputs["dataset_split_authority"]
    cg = {r["sample_id"]: r["content_group_id"] for r in firewall.read_permitted_rows(repo, ["sample_id",
                                                                                           "content_group_id"])
          if r["split"] == "VAL"}
    frames = [dict(f, content_group_id=cg[f["sample_id"]]) for f in pops["pools"]["val"]]
    return {"frames": frames, "split": "VAL",
            "expected_counts": expected_counts(repo, "VAL", ds["m3_split_counts"]["sha256"])}


def attack_vocabulary(repo, inputs: dict) -> tuple[list[str], dict]:
    import yaml
    p = Path(repo) / ATTACK_MAP
    if sha_file(p) != inputs["dataset_split_authority"]["attack_map"]["sha256"]:
        raise EvaluatorIntegrityError("attack_map_v1 differs from the frozen value")
    doc = yaml.safe_load(p.read_text())
    macros = sorted({v["attack_macro"] for ds in doc["mapped"].values() for v in ds.values()})
    siw = {t: v["attack_macro"] for t, v in doc["mapped"]["siwmv2"].items()}
    if len(siw) != 14 or "live" in macros:
        raise EvaluatorIntegrityError("attack map vocabulary is not the frozen 14-token SiW-Mv2 map")
    return macros, siw


# ------------------------------------------------------------------------------------------------ checkpoint
def load_detector(path, file_sha256: str, state_sha256: str, device: str = "cpu"):
    """Verify the checkpoint file hash on the exact bytes that are then deserialized (weights_only), verify the state
    hash, load strictly into ResNet-18 with a one-logit head."""
    import torch
    import torchvision
    from . import resnet_runner as R
    p = Path(path)
    if p.is_symlink() or not p.is_file():
        raise EvaluatorIntegrityError(f"checkpoint {p} is missing, not a regular file, or a symlink")
    raw = p.read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != file_sha256:
        raise EvaluatorIntegrityError(f"checkpoint SHA256 {got} != frozen {file_sha256}: refused")
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if R.state_sha256(state) != state_sha256:
        raise EvaluatorIntegrityError("checkpoint state SHA256 differs from the frozen value: refused")
    model = torchvision.models.resnet18(weights=None)
    model.fc = torch.nn.Linear(512, 1)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def score_frames(model, frames, load, policy, workers: int = 8) -> list[dict]:
    """The frozen VAL inference path (science_runner._predict), unchanged; frames must be in ascending sample_id."""
    from concurrent.futures import ThreadPoolExecutor
    from . import science_runner as SR
    ids = [f["sample_id"] for f in frames]
    if ids != sorted(ids) or len(set(ids)) != len(ids):
        raise EvaluatorIntegrityError("frames must be unique and in ascending sample_id order (frozen VAL order)")
    pool = ThreadPoolExecutor(max_workers=workers) if workers > 0 else None
    try:
        return SR._predict(model, frames, load, policy, pool)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)


# ------------------------------------------------------------------------------------------------- outputs
def create_output_dir(out_dir: Path, mode: str) -> Path:
    out_dir = Path(out_dir)
    under_test_root = os.path.realpath(out_dir).startswith(os.path.realpath(TEST_OUTPUT_ROOT) + os.sep)
    if mode == MODE_VAL_REPLAY and under_test_root:
        raise EvaluatorIntegrityError("a VAL replay must not write under the TEST output root")
    if mode == MODE_TEST and not under_test_root:
        raise EvaluatorIntegrityError("a TEST evaluation writes only under the authority's TEST output root")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    os.mkdir(out_dir, 0o700)                        # create-only: FileExistsError if this detector was evaluated
    return out_dir


def _write_json(path: Path, obj) -> str:
    data = (json.dumps(obj, indent=1, sort_keys=True, default=str) + "\n").encode()
    with open(path, "xb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    return hashlib.sha256(data).hexdigest()


def write_outputs(out_dir: Path, *, rows: list[dict], evaluation: dict, provenance: dict) -> dict:
    from . import resnet_runner as R
    shas = {"predictions.parquet": R.write_parquet(rows, out_dir / "predictions.parquet"),
            "evaluation.json": _write_json(out_dir / "evaluation.json", E.to_jsonable(evaluation))}
    provenance = dict(provenance, outputs_sha256=dict(shas))
    shas["provenance.json"] = _write_json(out_dir / "provenance.json", provenance)
    return shas


SCORE_COLUMNS = ("sample_id", "dataset", "subject_id_global", "video_id", "frame_index", "y_true", "attack_raw",
                 "attack_macro", "content_group_id", "logit_hex", "p_frame")


def score_records(scored, run: dict, split: str) -> list[dict]:
    """Raw frame scores with provenance, written BEFORE any metric is computed so that a metric failure never
    requires a second inference pass (one evaluation per frozen detector)."""
    return [dict({k: f[k] for k in SCORE_COLUMNS}, method_id=run["group"], track_id=run["track_id"],
                 seed=run["detector_seed"], checkpoint_file_sha256=run["checkpoint_file_sha256"],
                 checkpoint_state_sha256=run["checkpoint_state_sha256"], split=split)
            for f in sorted(scored, key=lambda r: r["sample_id"])]


def evaluate_detector(*, repo, run: dict, population: dict, model, load, policy, mode: str, out_dir: Path,
                      inputs: dict, provenance: dict, workers: int = 8) -> dict:
    """Score once, persist the raw scores, then evaluate at the frozen threshold and write the outputs."""
    from . import resnet_runner as R
    macros, siw = attack_vocabulary(repo, inputs)
    threshold = float.fromhex(run["frozen_val_threshold_hex"])
    t0 = time.time()
    scored = score_frames(model, population["frames"], load, policy, workers=workers)
    seconds = round(time.time() - t0, 3)
    scores_sha = R.write_parquet(score_records(scored, run, population["split"]), Path(out_dir) / "scores.parquet")
    prov = dict(provenance, mode=mode, group=run["group"], seed=run["detector_seed"], track_id=run["track_id"],
                checkpoint_file_sha256=run["checkpoint_file_sha256"], checkpoint_state_sha256=run["checkpoint_state_sha256"],
                frozen_val_threshold_hex=run["frozen_val_threshold_hex"], selected_epoch=run["selected_epoch"],
                inference_seconds=seconds, frames=len(scored), scores_sha256=scores_sha,
                evaluator_code_sha256=code_sha256(repo), python=sys.version.split()[0], argv=sys.argv)
    try:
        ev = E.evaluate(scored, threshold, attack_macros=macros, siw_token_to_macro=siw,
                        expected_sample_ids=[f["sample_id"] for f in population["frames"]],
                        expected_counts=population["expected_counts"])
        rows = E.prediction_records(scored, threshold, run=run, split=population["split"],
                                    label="SCIENTIFIC_TEST" if mode == MODE_TEST else "VAL_REPLAY_QUALIFICATION_NON_SCIENTIFIC",
                                    split_manifest_sha256=inputs["dataset_split_authority"]["split_v1_sha256"])
    except Exception as e:                                  # noqa: BLE001 -- scores are already persisted
        prov.update(status="METRICS_FAILED_SCORES_PRESERVED", metric_error=repr(e))
        _write_json(Path(out_dir) / "provenance.json", prov)
        raise
    prov["status"] = ev["status"]
    shas = write_outputs(out_dir, rows=rows, evaluation=ev, provenance=prov)
    shas["scores.parquet"] = scores_sha
    return {"status": ev["status"], "outputs": shas, "frames": len(rows), "videos": len(ev["videos"])}
