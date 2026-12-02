"""M11 report builder: 24 per-detector evaluations -> result tables (CSV) and figures (PNG).

    python tools/m11_test_report.py --split TEST --out <dir>                        (needs the ACTIVE TEST authority)
    python tools/m11_test_report.py --split VAL --runs-root <val-replay dir> --out <dir>    (qualification dry run)

For every frozen detector <runs-root>/<G>/seed_<S>/ must hold scores.parquet, evaluation.json and provenance.json from
tools/run_m11_test_eval.py. The builder re-verifies each scores file against its provenance hash and the frozen
inventory (group, seed, track, checkpoint hashes, split), re-computes the whole evaluation from the persisted scores at
the frozen threshold and requires it to equal the stored evaluation.json exactly; then it aggregates over seeds
(m11_reporting), computes the owner-ruling R2 cluster bootstrap CIs per detector seed from the same saved scores
(m11_bootstrap; all replicate values written to bootstrap_replicates.parquet for the independent audit) and renders the
figures from the written CSVs (m11_plots). The output directory is create-only. No inference is ever re-run.
Reading TEST predictions requires the ACTIVE TEST authority; without it the TEST mode refuses before opening anything.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main(argv=None, repo: Path = ROOT) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("TEST", "VAL"), required=True)
    ap.add_argument("--runs-root")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from gpatbench.downstream import m11_test_runner as RUN
    if a.split == "TEST":
        try:
            auth = RUN.load_active_authority(repo)
        except RUN.TestAuthorityError as e:
            print(json.dumps({"status": "REFUSED", "reason": str(e)}))
            return 3
        inputs, runs_root, label = auth.inputs, Path(RUN.TEST_OUTPUT_ROOT), "SCIENTIFIC_TEST"
        if a.runs_root and Path(a.runs_root) != runs_root:
            print(json.dumps({"status": "REFUSED", "reason": "TEST reports read only the authority output root"}))
            return 3
    else:
        if not a.runs_root:
            print(json.dumps({"status": "REFUSED", "reason": "--runs-root is required for VAL"}))
            return 3
        inputs, runs_root, label = RUN.load_inputs(repo), Path(a.runs_root), "VAL_REPLAY_QUALIFICATION_NON_SCIENTIFIC"
        if str(runs_root.resolve()).startswith(RUN.TEST_OUTPUT_ROOT):
            print(json.dumps({"status": "REFUSED", "reason": "VAL reports never read the TEST output root"}))
            return 3
    import pyarrow.parquet as pq
    from gpatbench.downstream import m11_bootstrap as BS, m11_evaluation as E, m11_reporting as REP
    macros, siw = RUN.attack_vocabulary(repo, inputs)
    counts = RUN.expected_counts(repo, a.split, inputs["dataset_split_authority"]["m3_split_counts"]["sha256"])
    results, per_run, replicate_rows, fail_closed_cells = [], [], [], []
    for run in inputs["runs"]:
        d = runs_root / run["group"] / f"seed_{run['detector_seed']}"
        prov = json.loads((d / "provenance.json").read_text())
        raw = (d / "scores.parquet").read_bytes()
        if sha_bytes(raw) != prov["scores_sha256"]:
            raise SystemExit(f"{d}: scores.parquet differs from its provenance hash")
        rows = pq.read_table(d / "scores.parquet").to_pylist()
        ident = {(r["method_id"], r["seed"], r["track_id"], r["checkpoint_file_sha256"], r["checkpoint_state_sha256"],
                  r["split"]) for r in rows}
        want = {(run["group"], run["detector_seed"], run["track_id"], run["checkpoint_file_sha256"],
                 run["checkpoint_state_sha256"], a.split)}
        if ident != want or prov["frozen_val_threshold_hex"] != run["frozen_val_threshold_hex"]:
            raise SystemExit(f"{d}: provenance differs from the frozen inventory")
        t = float.fromhex(run["frozen_val_threshold_hex"])
        ev = E.evaluate(rows, t, attack_macros=macros, siw_token_to_macro=siw, expected_counts=counts)
        stored = json.loads((d / "evaluation.json").read_text())
        recomputed = json.loads(json.dumps(E.to_jsonable(ev), sort_keys=True, default=str))
        # the runner also checked the authoritative sample-id set (population.sample_ids); the report has no manifest
        # access, so it compares everything else exactly and the per-dataset counts of the population section
        if {k: v for k, v in recomputed.items() if k != "population"} != \
                {k: v for k, v in stored.items() if k != "population"} \
                or stored["population"].get("counts") != recomputed["population"]["counts"] \
                or stored["population"].get("sample_ids") != "EQUAL":
            raise SystemExit(f"{d}: evaluation.json does not equal the evaluation recomputed from scores.parquet")
        try:
            bs = BS.bootstrap(rows, t, group=run["group"], seed=run["detector_seed"])
        except BS.ClusterIdUnavailable as e:
            raise SystemExit(f"{d}: CLUSTER_ID_UNAVAILABLE ({e}) -- R2 fail closed")
        for m, vals in bs.pop("replicates").items():
            replicate_rows += [{"method_id": run["group"], "seed": run["detector_seed"], "metric": m, "replicate": i,
                                "value": v} for i, v in enumerate(vals)]
            if bs["metrics"][m]["status"] != "VALID":
                fail_closed_cells.append(f"{run['group']}|{run['detector_seed']}|{m}: {bs['metrics'][m]['reason']}")
        results.append({"group": run["group"], "seed": run["detector_seed"], "track_id": run["track_id"],
                        "checkpoint_file_sha256": run["checkpoint_file_sha256"],
                        "threshold_hex": prov["frozen_val_threshold_hex"], "evaluation": ev, "bootstrap": bs})
        per_run.append({"group": run["group"], "seed": run["detector_seed"], "scores_sha256": prov["scores_sha256"],
                        "evaluation_sha256": sha_bytes((d / "evaluation.json").read_bytes()), "status": ev["status"]})
    tables = REP.build_tables(results, inputs["runs"], label=label)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    shas = {}
    for name, data in tables.items():
        (out / name).write_bytes(data)
        shas[name] = sha_bytes(data)
    import pyarrow as pa
    pq.write_table(pa.Table.from_pylist(replicate_rows, schema=pa.schema([
        ("method_id", pa.string()), ("seed", pa.int64()), ("metric", pa.string()), ("replicate", pa.int64()),
        ("value", pa.float64())])), out / "bootstrap_replicates.parquet")
    shas["bootstrap_replicates.parquet"] = sha_bytes((out / "bootstrap_replicates.parquet").read_bytes())
    (out / "bootstrap_summary.json").write_text(json.dumps([{k: v for k, v in r["bootstrap"].items()}
                                                            for r in results], indent=1, sort_keys=True) + "\n")
    shas["bootstrap_summary.json"] = sha_bytes((out / "bootstrap_summary.json").read_bytes())
    figures, fig_note = [], None
    try:
        from gpatbench.downstream import m11_plots as PL
        prim = [g for g in dict.fromkeys(r["group"] for r in inputs["runs"])
                if inputs["method_and_track_labels"]["mapping"][g] in REP.PRIMARY_TRACKS]
        sec = [g for g in dict.fromkeys(r["group"] for r in inputs["runs"])
               if inputs["method_and_track_labels"]["mapping"][g] == REP.SECONDARY_TRACK]
        tables_from_disk = {n: (out / n).read_bytes() for n in tables}        # figures only from the written CSVs
        figures = PL.render_all(tables_from_disk, out / "figures", primary=prim, secondary=sec)
        shas.update({f"figures/{f}": sha_bytes((out / "figures" / f).read_bytes()) for f in figures})
    except ImportError as e:
        fig_note = f"figures not rendered: {e}"
    manifest = {"record": "M11_REPORT", "split": a.split, "label": label, "runs_root": str(runs_root),
                "inputs_sha256": RUN.sha_file(repo / RUN.INPUTS), "evaluator_code_sha256": RUN.code_sha256(repo),
                "runs": per_run, "outputs_sha256": shas, "figures_note": fig_note,
                "primary_view": "RAW_MATCHED", "ci95": "R2 cluster bootstrap per detector seed (T06e)",
                "bootstrap_fail_closed_cells": fail_closed_cells,
                "owner_rulings_sha256": RUN.sha_file(repo / RUN.OWNER_RULINGS), "numpy_version": __import__("numpy").__version__}
    (out / "REPORT_MANIFEST.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"status": "OK", "tables": len(tables), "figures": len(figures), "out": str(out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
