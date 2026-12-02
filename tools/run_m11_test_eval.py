"""M11 previous-work TEST evaluator CLI: one frozen detector per invocation.

SCIENTIFIC_TEST (refuses unless configs/amendments/m11_previous_work_test_evaluation_authority.yaml is the ACTIVE,
owner-approved authority binding the frozen inventory and this evaluator source; only a DRAFT exists today):

    env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 \
        PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 \
        ~/workdir/envs/gpat-m8-downstream/bin/python -B tools/run_m11_test_eval.py --mode test \
        --group <G> --seed <S> --runtime-root ~/workdir/GPAT_TransferBench_runtime

VAL_REPLAY_QUALIFICATION (no TEST input; VAL only; output to a scratch directory outside the TEST output root):

    ... tools/run_m11_test_eval.py --mode val-replay --group <G> --seed <S> --runtime-root <rt> --out-dir <scratch>

Exit codes: 0 evaluated (status COMPLETE), 1 evaluation failed or FAIL_CLOSED_INCOMPLETE (evidence kept),
3 refused before any data access (no authority, unknown detector, environment/GPU mismatch, busy lock, output exists).
The authority check is the first action of the test mode: nothing else is imported or opened before it passes.
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

LOCK_FILE = "~/workdir/m11_test_eval.lock"


def refuse(reason: str) -> int:
    print(json.dumps({"status": "REFUSED", "reason": reason}))
    return 3


def main(argv=None, repo: Path = ROOT) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("test", "val-replay"), required=True)
    ap.add_argument("--group", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--runtime-root", required=True)
    ap.add_argument("--out-dir", help="val-replay only: scratch output directory (created, must not exist)")
    a = ap.parse_args(argv)
    from gpatbench.downstream import m11_test_runner as RUN
    if a.mode == "test":
        try:
            auth = RUN.load_active_authority(repo)          # first action: nothing else is opened before this
        except RUN.TestAuthorityError as e:
            return refuse(str(e))
        if a.out_dir:
            return refuse("--out-dir is not accepted in test mode (the authority fixes the output root)")
        inputs, mode = auth.inputs, RUN.MODE_TEST
        root = auth.record.get("output_root")
        if root != RUN.TEST_OUTPUT_ROOT:
            return refuse("authority output root differs from the evaluator's TEST output root")
        out_dir = Path(root) / a.group / f"seed_{a.seed}"
    else:
        if not a.out_dir:
            return refuse("val-replay needs --out-dir")
        auth, inputs, mode, out_dir = None, RUN.load_inputs(repo), RUN.MODE_VAL_REPLAY, Path(a.out_dir)
    try:
        run = RUN.resolve_run(inputs, a.group, a.seed)
    except RUN.EvaluatorIntegrityError as e:
        return refuse(str(e))
    from gpatbench.downstream import audit_hook, m10_launcher as L, science_runner as SR
    env = L.env_identity()
    exp = inputs["environment"]["expected"]
    bad_env = {k: (env.get(k), v) for k, v in exp.items() if env.get(k) != v}
    if bad_env or RUN.sha_file(repo / inputs["environment"]["lock_path"]) != inputs["environment"]["lock_sha256"]:
        return refuse(f"environment differs from the frozen lock: {bad_env}")
    gpu = L.gpu_identity()
    g0 = [g for g in gpu["gpus"] if g["uuid"] == inputs["environment"]["gpu"]["uuid"]]
    if not g0 or g0[0]["name"] != inputs["environment"]["gpu"]["name"] or g0[0]["driver"] != inputs["environment"]["gpu"]["driver"]:
        return refuse("GPU identity differs from the frozen binding")
    if g0[0]["free_mib"] < inputs["environment"]["gpu"]["free_floor_mib"]:
        return refuse(f"insufficient free GPU memory {g0[0]['free_mib']} MiB (floor "
                      f"{inputs['environment']['gpu']['free_floor_mib']}); nothing is adjusted")
    if L.other_detector_processes():
        return refuse("an M10 detector process is running")
    lock = L.ExclusiveLock(LOCK_FILE)
    if not lock.acquire():
        return refuse("another M11 evaluation holds the lock")
    try:
        policy = SR.load_science_precision(repo)
        try:
            out = RUN.create_output_dir(out_dir, mode)
        except FileExistsError:
            return refuse(f"{out_dir} exists: this detector was already evaluated (one evaluation per detector)")
        except RUN.EvaluatorIntegrityError as e:
            return refuse(str(e))
        status = {"status": "STARTED", "utc": L.utc(), "mode": mode}
        try:
            SR.configure(policy)
            population = RUN.read_test_population(repo, auth) if mode == RUN.MODE_TEST \
                else RUN.read_val_population(repo, inputs)
            faces_root = Path(a.runtime_root).expanduser() / "data" / "processed" / "faces_256"
            audit_hook.install(faces_root, [f["face_rel_path"] for f in population["frames"]], out / "firewall_report.json")
            reader = L.VerifiedReader(faces_root)
            model = RUN.load_detector(run["checkpoint_path"], run["checkpoint_file_sha256"],
                                      run["checkpoint_state_sha256"], device=policy.device)
            prov = {"authority_sha256": None if auth is None else auth.sha256, "inputs_sha256": RUN.sha_file(repo / RUN.INPUTS),
                    "environment": env, "gpu": gpu, "precision_policy": policy.record(),
                    "determinism": SR.determinism_record(), "git_head": L._git(repo, "rev-parse", "HEAD"),
                    "git_status_porcelain": L._git(repo, "status", "--porcelain"), "start_utc": status["utc"]}
            res = RUN.evaluate_detector(repo=repo, run=run, population=population, model=model,
                                        load=lambda f: reader.read(f["face_rel_path"], f["face_sha256"]), policy=policy,
                                        mode=mode, out_dir=out, inputs=inputs, provenance=prov)
            fw = audit_hook.write_report()
            res.update(firewall=fw, reader=reader.summary(), out_dir=str(out), end_utc=L.utc())
            (out / "run_status.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
            print(json.dumps({k: res[k] for k in ("status", "frames", "videos", "out_dir")}))
            return 0 if res["status"] == "COMPLETE" and fw["violation_count"] == 0 else 1
        except Exception as e:                                      # noqa: BLE001 -- evidence kept, nonzero exit
            (out / "run_status.json").write_text(json.dumps({"status": "FAILED", "error": repr(e),
                                                             "traceback": traceback.format_exc()}, indent=1) + "\n")
            print(json.dumps({"status": "FAILED", "error": repr(e)}))
            return 1
    finally:
        lock.release()


if __name__ == "__main__":
    sys.exit(main())
