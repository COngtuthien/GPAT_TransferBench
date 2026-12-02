"""M11 R2 pre-implementation probe of the bootstrap cluster schema on NON-TEST data (VAL; TRAIN for context).

    .venv/bin/python tools/m11_bootstrap_schema_probe.py --out outputs/audit/M11_PRETEST/BOOTSTRAP_SCHEMA_PROBE.json

Reads manifests/split_v1.parquet only through the frozen firewall reader (gpatbench/downstream/firewall.
read_permitted_rows: hash-checked, TEST rows removed by the parquet row filter) -- the same reader the M10 runs used.
Answers, per dataset and split: are the R2 cluster keys (subject_id_global for CASIA-FASD/MSU-MFSD, content_group_id for
SiW-Mv2) present, constant within each canonical video, confined to one dataset; can a cluster hold both classes or
several attack types; cluster and video counts; whether every resample of the dataset's clusters must contain both
classes. No TEST row reaches Python; nothing about TEST is counted.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

KEY = {"casia_fasd": "subject_id_global", "msu_mfsd": "subject_id_global", "siwmv2": "content_group_id"}


def main(argv=None) -> int:
    from gpatbench.downstream import firewall
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rows = firewall.read_permitted_rows(ROOT, ["sample_id", "dataset", "subject_id_global", "video_id",
                                               "label_binary", "attack_macro", "content_group_id"])
    assert {r["split"] for r in rows} <= {"TRAIN", "VAL"}
    out = {"record": "M11_BOOTSTRAP_SCHEMA_PROBE", "splits_read": sorted({r["split"] for r in rows}),
           "test_rows_read": 0, "cluster_key": KEY, "by_split": {}}
    for split in ("VAL", "TRAIN"):
        res = {}
        for ds, key in KEY.items():
            vids = defaultdict(set)
            for r in rows:
                if r["split"] == split and r["dataset"] == ds:
                    vids[r["video_id"]].add((r[key], r["label_binary"], r["attack_macro"]))
            cl = defaultdict(list)
            for v in vids.values():
                k, y, m = next(iter(v))
                cl[k].append((y, m))
            sizes = sorted(len(x) for x in cl.values())
            res[ds] = {"cluster_key": key, "videos": len(vids),
                       "key_constant_within_video": all(len(v) == 1 for v in vids.values()),
                       "null_key_videos": sum(len(x) for k, x in cl.items() if k is None),
                       "clusters": len(cl),
                       "clusters_with_both_classes": sum(1 for x in cl.values() if len({y for y, _ in x}) == 2),
                       "clusters_live_only": sum(1 for x in cl.values() if {y for y, _ in x} == {0}),
                       "clusters_spoof_only": sum(1 for x in cl.values() if {y for y, _ in x} == {1}),
                       "clusters_with_several_attack_macros": sum(1 for x in cl.values()
                                                                  if len({m for y, m in x if y == 1}) > 1),
                       "videos_per_cluster_min_median_max": [sizes[0], sizes[len(sizes) // 2], sizes[-1]],
                       "every_resample_has_both_classes": all(len({y for y, _ in x}) == 2 for x in cl.values())}
        keys_by_ds = {ds: {r[KEY[ds]] for r in rows if r["split"] == split and r["dataset"] == ds} for ds in KEY}
        res["cluster_keys_disjoint_across_datasets"] = all(
            not (keys_by_ds[a_] & keys_by_ds[b_]) for a_ in KEY for b_ in KEY if a_ < b_)
        out["by_split"][split] = res
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out["by_split"]["VAL"], sort_keys=True)[:1500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
