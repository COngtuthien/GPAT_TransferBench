"""M11 VAL-replay qualification: does the TEST evaluator path reproduce the frozen M10 VAL scoring bit for bit?

Runs on the GPU host, read-only, self-contained (stdin), no GPU, VAL evidence only:

    ssh HOST "cd /tmp && ~/workdir/envs/gpat-m8-downstream/bin/python -I -B - --replay-root ~/workdir/m11_qual/val_replay \
              --out ~/workdir/m11_qual/val_replay_compare.json" < tools/m11_val_replay_compare.py

For each of the 24 frozen detectors it compares the evaluator's VAL replay (scores.parquet, predictions.parquet,
evaluation.json; produced by tools/run_m11_test_eval.py --mode val-replay with the frozen checkpoint) against the
M10 run root's selected-epoch VAL prediction file written during training (detector/predictions_val_epochNN.parquet):
  R1 same sample ids in the same order
  R2 logit_hex identical for every frame (bitwise), hence p_frame identical
  R3 video_score, pred_frame, pred_video, threshold columns identical
  R4 the evaluator's VAL ACER / AUC at the frozen threshold equal selection.json val_acer / val_auc (exact rationals)
  R5 the replay's checkpoint hashes equal the run root's selection.json
"""
import argparse
import hashlib
import json
import os
import sys
from fractions import Fraction
from pathlib import Path

M10_ROOT = "/media/ext_data/student20261_gpat_m10_detectors"
GROUPS = ["E00", "E01", "E02", "E03", "E04", "E05", "E06b", "E06c"]
SEEDS = [42, 1337, 2026]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None):
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay-root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rr = Path(os.path.expanduser(a.replay_root))
    res = {"record": "M11_VAL_REPLAY_COMPARISON", "replay_root": str(rr), "runs": {}}
    for s in SEEDS:
        for g in GROUPS:
            root = Path(M10_ROOT) / g / f"seed_{s}" / "detector"
            sel = json.loads((root / "selection.json").read_text())
            ref_p = root / f"predictions_val_epoch{sel['selected_epoch']:02d}.parquet"
            ref = pq.read_table(ref_p).to_pylist()
            d = rr / g / f"seed_{s}"
            sc = pq.read_table(d / "scores.parquet").to_pylist()
            pr = pq.read_table(d / "predictions.parquet").to_pylist()
            ev = json.loads((d / "evaluation.json").read_text())
            prov = json.loads((d / "provenance.json").read_text())
            chk = {}
            chk["R1_same_ids_same_order"] = [r["sample_id"] for r in sc] == [r["sample_id"] for r in ref] \
                == [r["sample_id"] for r in pr]
            chk["R2_logits_bitwise"] = all(x["logit_hex"] == y["logit_hex"] and x["p_frame"] == y["p_frame"]
                                           for x, y in zip(sc, ref)) and len(sc) == len(ref) == 3121
            chk["R3_derived_columns"] = all(x[k] == y[k] for x, y in zip(pr, ref)
                                            for k in ("video_score", "pred_frame", "pred_video", "threshold",
                                                      "dataset", "video_id", "y_true", "attack_macro", "attack_raw",
                                                      "track_id", "method_id", "seed", "checkpoint_sha256"))
            vl = ev["video_level"]
            chk["R4_val_acer_auc"] = Fraction(vl["ACER"]["exact"] if isinstance(vl["ACER"], dict) else vl["ACER"]) \
                == Fraction(sel["val_acer"]) and Fraction(vl["AUC"]["exact"] if isinstance(vl["AUC"], dict)
                                                          else vl["AUC"]) == Fraction(sel["val_auc"]) \
                and ev["threshold_hex"] == sel["frozen_val_threshold_hex"] and ev["status"] == "COMPLETE"
            chk["R5_checkpoint_identity"] = prov["checkpoint_file_sha256"] == sel["checkpoint_file_sha256"] \
                and prov["checkpoint_state_sha256"] == sel["checkpoint_state_sha256"]
            n_diff = sum(1 for x, y in zip(sc, ref) if x["logit_hex"] != y["logit_hex"])
            res["runs"][f"{g}|{s}"] = {"ok": all(chk.values()), "checks": chk, "frames": len(sc),
                                      "logit_mismatches": n_diff, "reference": str(ref_p),
                                      "reference_sha256": sha(ref_p), "replay_scores_sha256": sha(d / "scores.parquet"),
                                      "inference_seconds": prov.get("inference_seconds")}
            print(g, s, res["runs"][f"{g}|{s}"]["ok"], n_diff, file=sys.stderr)
    n = sum(v["ok"] for v in res["runs"].values())
    res["runs_identical"] = n
    res["status"] = "VAL_REPLAY_BITWISE_IDENTICAL_24_OF_24" if n == 24 else f"VAL_REPLAY_MISMATCH_{n}_OF_24"
    Path(os.path.expanduser(a.out)).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"status": res["status"]}))
    return 0 if n == 24 else 1


if __name__ == "__main__":
    raise SystemExit(main())
