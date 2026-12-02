"""M11 subject/content-group cluster bootstrap 95% CI (spec 18; owner ruling R2, configs/amendments/
m11_test_owner_rulings.yaml). numpy only; operates on saved frame scores (never re-infers).

Protocol (fixed before TEST access):
  scope         overall video-level ACER at the frozen VAL threshold (never refitted) and ROC-AUC; one analysis per
                (method, detector seed, metric); no CI for other metrics, subgroups, frames or cross-track diagnostics
  videos        canonical video = (dataset, video_id); video score = mean of its frame probabilities
                (metrics.aggregate_videos, unchanged)
  clusters      casia_fasd / msu_mfsd: subject_id_global; siwmv2: content_group_id (a PROXY for subject, owner Q-14);
                id must be present and constant within each video and must not occur in two datasets, otherwise
                CLUSTER_ID_UNAVAILABLE (fail closed; no id is invented)
  resampling    10,000 replicates; in each replicate, for every dataset d (order casia_fasd, msu_mfsd, siwmv2; clusters
                sorted by id string) draw n_d cluster indices with rng.integers(0, n_d, size=n_d); a cluster drawn k
                times contributes all its videos k times; the metric is recomputed on the pooled resampled videos
  rng           domain 'gpatbench.m11.bootstrap.v1|<group>|<seed>|<metric>'; seed_int = int.from_bytes(sha256(domain
                UTF-8).digest(), 'big'); numpy.random.Generator(numpy.random.PCG64(seed_int))
  metrics       exact integers: ACER = (FN*n_live + FP*n_spoof) / (2*n_spoof*n_live) (weighted counts at the frozen
                threshold, D4 >=); AUC = sum_p w_p (2*W_neg(<s_p) + W_neg(=s_p)) / (2*W_pos*W_neg) (Mann-Whitney, ties
                1/2); each converted to float by one correctly rounded Python int division
  undefined     a replicate without live or spoof videos is undefined; none is discarded or replaced; if any of the
                10,000 is undefined the CI is N/A 'UNDEFINED_REPLICATES:<k>/10000' (fail closed for that cell)
  ci            numpy.quantile(replicates, [0.025, 0.975], method='linear')
"""
from __future__ import annotations

import hashlib
from typing import Sequence

from . import metrics as M

B = 10000
METRICS = ("ACER", "AUC")
DATASET_ORDER = ("casia_fasd", "msu_mfsd", "siwmv2")
CLUSTER_KEY = {"casia_fasd": "subject_id_global", "msu_mfsd": "subject_id_global", "siwmv2": "content_group_id"}
UNIT_LABEL = {"casia_fasd": "subject_id_global", "msu_mfsd": "subject_id_global",
              "siwmv2": "content_group_id (proxy for subject: SiW-Mv2 subject identity unavailable, owner Q-14)"}
RULE = "SPOOF_IF_SCORE_GE_THRESHOLD"
QUANTILE_METHOD = "linear"
DOMAIN = "gpatbench.m11.bootstrap.v1|{group}|{seed}|{metric}"


class ClusterIdUnavailable(ValueError):
    pass


def rng_identity(group: str, seed: int, metric: str) -> dict:
    d = DOMAIN.format(group=group, seed=seed, metric=metric)
    h = hashlib.sha256(d.encode("utf-8")).digest()
    return {"domain": d, "sha256": h.hex(), "seed_int": int.from_bytes(h, "big")}


def make_rng(group: str, seed: int, metric: str):
    import numpy as np
    return np.random.Generator(np.random.PCG64(rng_identity(group, seed, metric)["seed_int"]))


def cluster_videos(frames: Sequence[dict]) -> list[dict]:
    """Video rows {dataset, video_id, y_true, video_score, cluster} with the R2 cluster id; fail closed on any
    missing, varying or cross-dataset cluster id."""
    vids = M.aggregate_videos(list(frames))
    keys = {}
    for f in frames:
        ds = f["dataset"]
        if ds not in CLUSTER_KEY:
            raise ClusterIdUnavailable(f"dataset {ds!r} has no approved bootstrap unit")
        c = f.get(CLUSTER_KEY[ds])
        if c is None or c == "":
            raise ClusterIdUnavailable(f"{f['sample_id']}: {CLUSTER_KEY[ds]} missing")
        k = (ds, f["video_id"])
        if keys.setdefault(k, c) != c:
            raise ClusterIdUnavailable(f"video {k} has more than one {CLUSTER_KEY[ds]}")
    owner = {}
    for (ds, _), c in keys.items():
        if owner.setdefault(c, ds) != ds:
            raise ClusterIdUnavailable(f"cluster id {c!r} occurs in two datasets")
    return [dict(v, cluster=keys[(v["dataset"], v["video_id"])]) for v in vids]


def design(videos: Sequence[dict]) -> dict:
    """Cluster index structure: per dataset the sorted cluster ids and, per video, its (dataset position, cluster)."""
    clusters = {ds: sorted({v["cluster"] for v in videos if v["dataset"] == ds}, key=str) for ds in DATASET_ORDER}
    clusters = {ds: c for ds, c in clusters.items() if c}
    offset, col = 0, {}
    for ds, cs in clusters.items():
        for j, c in enumerate(cs):
            col[(ds, c)] = offset + j
        offset += len(cs)
    return {"clusters": clusters, "n_total": offset, "video_col": [col[(v["dataset"], v["cluster"])] for v in videos]}


def draw_multiplicities(rng, des: dict, n_rep: int = B):
    """(n_rep x n_clusters) int64 multiplicity matrix in the protocol's draw order."""
    import numpy as np
    m = np.zeros((n_rep, des["n_total"]), dtype=np.int64)
    sizes = [(len(cs)) for cs in des["clusters"].values()]
    for b in range(n_rep):
        off = 0
        for n in sizes:
            idx = rng.integers(0, n, size=n)
            m[b, off:off + n] = np.bincount(idx, minlength=n)
            off += n
    return m


def replicate_values(videos: Sequence[dict], threshold: float, metric: str, mult) -> list:
    """Exact metric for every replicate (float, or None when the replicate lacks a class)."""
    import numpy as np
    w = mult[:, np.asarray([v["_col"] for v in videos], dtype=np.int64)]                                                   # (B x videos) video multiplicities
    y = np.array([v["y_true"] for v in videos])
    s = [v["video_score"] for v in videos]
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    W_pos, W_neg = w[:, pos].sum(1), w[:, neg].sum(1)
    out = []
    if metric == "ACER":
        pred = np.array(M.predict_spoof(s, threshold, rule=RULE))
        fn = w[:, pos[pred[pos] == 0]].sum(1)
        fp = w[:, neg[pred[neg] == 1]].sum(1)
        for a, b_, ns, nl in zip(fn.tolist(), fp.tolist(), W_pos.tolist(), W_neg.tolist()):
            out.append(None if ns == 0 or nl == 0 else (a * nl + b_ * ns) / (2 * ns * nl))
        return out
    if metric != "AUC":
        raise ValueError(metric)
    neg_sorted = sorted(neg.tolist(), key=lambda i: s[i])
    neg_scores = [s[i] for i in neg_sorted]
    import bisect
    lo = np.array([bisect.bisect_left(neg_scores, s[p]) for p in pos], dtype=np.int64)
    hi = np.array([bisect.bisect_right(neg_scores, s[p]) for p in pos], dtype=np.int64)
    cs = np.zeros((w.shape[0], len(neg_sorted) + 1), dtype=np.int64)
    np.cumsum(w[:, neg_sorted], axis=1, out=cs[:, 1:])
    below, upto = cs[:, lo], cs[:, hi]
    twice = (w[:, pos] * (below + upto)).sum(1)                            # 2*below + equal = below + upto
    for t, p_, n_ in zip(twice.tolist(), W_pos.tolist(), W_neg.tolist()):
        out.append(None if p_ == 0 or n_ == 0 else t / (2 * p_ * n_))
    return out


def bootstrap(frames: Sequence[dict], threshold: float, *, group: str, seed: int, n_rep: int = B) -> dict:
    """R2 CIs of ACER and AUC for one detector seed. Raises ClusterIdUnavailable (fail closed) on cluster defects."""
    import numpy as np
    videos = cluster_videos(frames)
    des = design(videos)
    for v, c in zip(videos, des["video_col"]):
        v["_col"] = c
    y = [v["y_true"] for v in videos]
    s = [v["video_score"] for v in videos]
    pred = M.predict_spoof(s, threshold, rule=RULE)
    point = {"ACER": M.rates_from_counts(M.confusion_counts(y, pred))["ACER"], "AUC": M.auc(y, s)}
    res = {"group": group, "seed": seed, "threshold_hex": threshold.hex(), "n_resamples": n_rep,
           "numpy_version": np.__version__, "quantile_method": QUANTILE_METHOD,
           "units": {ds: UNIT_LABEL[ds] for ds in des["clusters"]},
           "clusters_per_dataset": {ds: len(c) for ds, c in des["clusters"].items()},
           "videos_per_dataset": {ds: sum(1 for v in videos if v["dataset"] == ds) for ds in des["clusters"]},
           "metrics": {}, "replicates": {}}
    for metric in METRICS:
        mult = draw_multiplicities(make_rng(group, seed, metric), des, n_rep)
        vals = replicate_values(videos, threshold, metric, mult)
        undefined = sum(1 for x in vals if x is None)
        nvid = mult[:, [v["_col"] for v in videos]].sum(1)
        r = {"point_estimate": float(point[metric]), "point_exact": f"{point[metric].numerator}/{point[metric].denominator}",
             "rng": {k: v for k, v in rng_identity(group, seed, metric).items() if k != "seed_int"},
             "valid_replicates": n_rep - undefined, "undefined_replicates": undefined,
             "resampled_videos_min_max": [int(nvid.min()), int(nvid.max())]}
        if undefined:
            r.update(status="N/A", reason=f"UNDEFINED_REPLICATES:{undefined}/{n_rep}", lower=None, upper=None)
        else:
            lo_, up_ = np.quantile(np.array(vals, dtype=np.float64), [0.025, 0.975], method=QUANTILE_METHOD).tolist()
            r.update(status="VALID", reason=None, lower=lo_, upper=up_)
        res["metrics"][metric] = r
        res["replicates"][metric] = vals
    for v in videos:
        del v["_col"]
    return res
