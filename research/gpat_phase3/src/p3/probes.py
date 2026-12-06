"""Diagnostic subband probes (P3.04). Not production detectors. Definitions: protocol_v1.yaml probes."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def roc_auc(y, s):
    """Rank-based AUC with ties; y in {0, 1}, positive = 1 (spoof)."""
    from scipy.stats import rankdata
    y = np.asarray(y).astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def eer_threshold(y, s):
    """Threshold t (decide spoof if s >= t) minimising |APCER - BPCER|; returns (t, eer)."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, float)
    ts = np.unique(s)
    # candidate thresholds: every unique score (decision s >= t)
    sp = np.sort(s[y])
    lv = np.sort(s[~y])
    apcer = np.searchsorted(sp, ts, side='left') / max(len(sp), 1)          # spoof scored below t -> accepted
    bpcer = 1 - np.searchsorted(lv, ts, side='left') / max(len(lv), 1)      # live scored >= t -> rejected
    k = int(np.argmin(np.abs(apcer - bpcer)))
    return float(ts[k]), float((apcer[k] + bpcer[k]) / 2)


def eer(y, s):
    return eer_threshold(y, s)[1]


def threshold_metrics(y, s, t):
    y = np.asarray(y).astype(bool)
    pred = np.asarray(s) >= t
    apcer = float((~pred[y]).mean()) if y.any() else np.nan
    bpcer = float(pred[~y].mean()) if (~y).any() else np.nan
    acer = (apcer + bpcer) / 2
    f1s = []
    for cls in (True, False):
        tp = ((pred == cls) & (y == cls)).sum()
        fp = ((pred == cls) & (y != cls)).sum()
        fn = ((pred != cls) & (y == cls)).sum()
        f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan)
    return {'apcer': apcer, 'bpcer': bpcer, 'acer': acer, 'balanced_accuracy': 1 - acer, 'macro_f1': float(np.nanmean(f1s))}


def make_model(kind, seed, pca=None):
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    steps = [SimpleImputer(strategy='median'), StandardScaler()]
    if pca:
        steps.append(PCA(n_components=pca, random_state=seed))
    if kind == 'lr':
        steps.append(LogisticRegression(C=1.0, solver='lbfgs', max_iter=5000, class_weight='balanced'))
    elif kind == 'mlp':
        steps.append(MLPClassifier(hidden_layer_sizes=(32,), activation='relu', solver='adam', alpha=1e-3,
                                   max_iter=300, random_state=seed))
    else:
        raise KeyError(kind)
    return make_pipeline(*steps)


def group_folds(y, groups, seed, n_splits=5):
    """StratifiedGroupKFold with the protocol fallback (5 -> 4 -> 3) if a fold lacks a class."""
    from sklearn.model_selection import StratifiedGroupKFold
    for k in (n_splits, 4, 3):
        sgk = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        folds = list(sgk.split(np.zeros(len(y)), y, groups))
        if all(len(np.unique(y[te])) == 2 and len(np.unique(y[tr])) == 2 for tr, te in folds):
            return folds, k
    raise RuntimeError('no feasible stratified group fold count')


def score_model(model, X):
    return model.predict_proba(X)[:, 1]


def cv_probe(X, y, groups, videos, datasets, kind, seed, pca=None, n_splits=5):
    """Out-of-fold scores + per-fold metrics (thresholds from the fitting partition only)."""
    folds, k = group_folds(y, groups, seed, n_splits)
    oof = np.full(len(y), np.nan)
    fold_id = np.full(len(y), -1)
    rows = []
    for f, (tr, te) in enumerate(folds):
        if set(groups[tr]) & set(groups[te]):
            raise RuntimeError('group overlap between fitting and held-out partitions')
        m = make_model(kind, seed, pca)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            m.fit(X[tr], y[tr])
        s_tr = score_model(m, X[tr])
        s_te = score_model(m, X[te])
        t, _ = eer_threshold(y[tr], s_tr)
        oof[te] = s_te
        fold_id[te] = f
        r = {'fold': f, 'n_fit': len(tr), 'n_test': len(te), 'n_groups_fit': len(set(groups[tr])),
             'n_groups_test': len(set(groups[te])), 'n_spoof_test': int(y[te].sum()), 'n_live_test': int((1 - y[te]).sum()),
             'auc': roc_auc(y[te], s_te), 'eer': eer(y[te], s_te), 'threshold': t, 'train_auc': roc_auc(y[tr], s_tr)}
        r.update(threshold_metrics(y[te], s_te, t))
        vd = pd.DataFrame({'v': videos[te], 's': s_te, 'y': y[te]}).groupby('v').agg(s=('s', 'mean'), y=('y', 'first'))
        r['video_auc'] = roc_auc(vd.y.values, vd.s.values)
        r['video_eer'] = eer(vd.y.values, vd.s.values) if vd.y.nunique() == 2 else np.nan
        for ds in np.unique(datasets[te]):
            msk = datasets[te] == ds
            r[f'auc_{ds}'] = roc_auc(y[te][msk], s_te[msk]) if len(np.unique(y[te][msk])) == 2 else np.nan
        rows.append(r)
    return oof, fold_id, pd.DataFrame(rows), k, folds


def transfer_probe(Xtr, ytr, Xte, yte, vte, kind, seed, pca=None):
    m = make_model(kind, seed, pca)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m.fit(Xtr, ytr)
    s_tr, s_te = score_model(m, Xtr), score_model(m, Xte)
    t, _ = eer_threshold(ytr, s_tr)
    r = {'auc': roc_auc(yte, s_te), 'eer': eer(yte, s_te), 'train_auc': roc_auc(ytr, s_tr), 'threshold': t,
         'n_fit': len(ytr), 'n_test': len(yte)}
    r.update(threshold_metrics(yte, s_te, t))
    vd = pd.DataFrame({'v': vte, 's': s_te, 'y': yte}).groupby('v').agg(s=('s', 'mean'), y=('y', 'first'))
    r['video_auc'] = roc_auc(vd.y.values, vd.s.values)
    return r


def dataset_identity_probe(X, dataset_codes, groups, seed):
    """3-class LR predicting the dataset; macro OvR AUC + balanced accuracy on group folds."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    proba = np.zeros((len(dataset_codes), 3))
    for tr, te in sgk.split(X, dataset_codes, groups):
        m = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                          LogisticRegression(C=1.0, max_iter=5000, class_weight='balanced'))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            m.fit(X[tr], dataset_codes[tr])
        proba[te] = m.predict_proba(X[te])
    return {'macro_auc_ovr': float(roc_auc_score(dataset_codes, proba, multi_class='ovr', average='macro')),
            'balanced_accuracy': float(balanced_accuracy_score(dataset_codes, proba.argmax(1)))}


def bootstrap_auc_ci(y, s, groups, B=1000, seed=42):
    rng = np.random.default_rng(seed)
    ug, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(ug))]
    reps = []
    for _ in range(B):
        ix = np.concatenate([members[g] for g in rng.integers(0, len(ug), len(ug))])
        if len(np.unique(y[ix])) == 2:
            reps.append(roc_auc(y[ix], s[ix]))
    return float(np.quantile(reps, 0.025)), float(np.quantile(reps, 0.975))
