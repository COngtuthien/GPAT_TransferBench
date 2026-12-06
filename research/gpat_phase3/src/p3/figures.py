"""Figures F01-F23 (PNG 300 dpi + PDF) from run outputs; every figure's plotted data is saved as CSV."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import common as C

CAT = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
LIVE, SPOOF = CAT[0], CAT[1]
INK, INK2, GRID = '#191919', '#666666', '#e7e7e7'
DS = ('casia_fasd', 'msu_mfsd', 'siwmv2')
DSN = {'casia_fasd': 'CASIA-FASD', 'msu_mfsd': 'MSU-MFSD', 'siwmv2': 'SiW-Mv2'}


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8.5, 'axes.titlesize': 9.5, 'axes.labelsize': 8.5, 'legend.fontsize': 7.5,
                         'axes.edgecolor': '#c2c2c2', 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                         'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
                         'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 100, 'savefig.dpi': 300,
                         'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'legend.frameon': False, 'lines.linewidth': 2})
    return plt


class Registry:
    def __init__(self, run):
        self.run = Path(run)
        self.fig = self.run / 'figures'
        self.data = self.fig / 'data'
        self.data.mkdir(parents=True, exist_ok=True)
        self.entries = []

    def save(self, fid, title, fig, data: pd.DataFrame, source, restricted=False, note=''):
        plt = _plt()
        png, pdf = self.fig / f'{fid}.png', self.fig / f'{fid}.pdf'
        fig.savefig(png, dpi=300, bbox_inches='tight', facecolor='white')
        fig.savefig(pdf, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        dp = self.data / f'{fid}.csv'
        C.atomic_write_df(dp, data)
        self.entries.append({'figure': fid, 'title': title, 'status': 'AVAILABLE', 'png': png.name, 'pdf': pdf.name,
                             'data_csv': f'data/{dp.name}', 'data_sha256': C.sha256_file(dp), 'png_sha256': C.sha256_file(png),
                             'source': source, 'contains_face_imagery': restricted, 'note': note})

    def unavailable(self, fid, title, reason):
        self.entries.append({'figure': fid, 'title': title, 'status': 'UNAVAILABLE', 'reason': reason})


def _box(ax, groups, labels, colors, ylabel):
    bp = ax.boxplot(groups, tick_labels=labels, patch_artist=True, widths=0.6, showfliers=False,
                    medianprops={'color': INK, 'linewidth': 1.2}, whiskerprops={'color': INK2}, capprops={'color': INK2})
    for p, c in zip(bp['boxes'], colors):
        p.set_facecolor(c)
        p.set_alpha(0.75)
        p.set_edgecolor('white')
    ax.set_ylabel(ylabel)


def build(run):
    plt = _plt()
    run = Path(run)
    R = Registry(run)
    al = pd.read_parquet(run / 'manifests/TRAIN_ALLOWLIST.parquet')
    v = pd.read_parquet(run / 'frequency/video_features.parquet')
    T = lambda n: pd.read_csv(run / 'tables' / f'{n}.csv')  # noqa: E731

    # F01 population
    d = al.drop_duplicates(['dataset', 'video_id']).groupby(['dataset', 'attack_macro']).size().rename('videos').reset_index()
    fr = al.groupby(['dataset', 'attack_macro']).size().rename('frames').reset_index()
    d = d.merge(fr, on=['dataset', 'attack_macro'])
    macros = ['live', 'print', 'replay', 'mask_2d', 'mask_3d', 'partial', 'makeup']
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.0), sharey=False)
    for ax, ds in zip(axes, DS):
        s = d[d.dataset == ds].set_index('attack_macro').reindex([m for m in macros if m in set(d[d.dataset == ds].attack_macro)])
        cols = [LIVE if m == 'live' else SPOOF for m in s.index]
        ax.bar(range(len(s)), s.videos, color=cols, width=0.7)
        ax.set_xticks(range(len(s)), s.index, rotation=35, ha='right')
        for i, (vv, ff) in enumerate(zip(s.videos, s.frames)):
            ax.text(i, vv, f'{vv}', ha='center', va='bottom', fontsize=7, color=INK2)
        ax.set_title(f'{DSN[ds]} ({int(s.frames.sum())} frames)')
        ax.set_ylabel('TRAIN videos')
    fig.suptitle('F01  Eligible TRAIN population by dataset and attack macro (blue = bona fide, orange = spoof)', fontsize=9.5)
    fig.tight_layout()
    R.save('F01_TRAIN_population_distribution', 'TRAIN population', fig, d, 'manifests/TRAIN_ALLOWLIST.parquet')

    # F02 representative wavelet decompositions (deterministic rule; contains faces -> restricted)
    rep_p = run / 'figures' / 'data' / 'F02_representatives.npz'
    if rep_p.exists():
        z = np.load(rep_p, allow_pickle=False)
        ids, imgs = z['sample_id'], z['images']
        meta = pd.DataFrame({'sample_id': ids, 'dataset': z['dataset'], 'attack_macro': z['attack_macro']})
        n = len(ids)
        fig, axes = plt.subplots(n, 4, figsize=(6.4, 1.6 * n))
        rows = []
        for i in range(n):
            x = imgs[i].astype(np.float64) / 127.5 - 1.0
            from .haar_ref import forward
            A, Rr, Cc, D = forward(x.transpose(2, 0, 1))
            axes[i, 0].imshow(imgs[i])
            for j, (b, name) in enumerate(((Rr, 'LH (prod cH)'), (Cc, 'HL (prod cV)'), (D, 'HH (prod cD)'))):
                mag = np.log10(np.abs(b).mean(0) + 1e-4)
                axes[i, j + 1].imshow(mag, cmap='Greys_r', vmin=-4, vmax=-0.5)
                if i == 0:
                    axes[i, j + 1].set_title(f'log10 |{name}|', fontsize=7)
            axes[i, 0].set_ylabel(f"{DSN[meta.dataset[i]]}\n{meta.attack_macro[i]}", fontsize=7)
            for a in axes[i]:
                a.set_xticks([])
                a.set_yticks([])
                a.grid(False)
            rows.append({'sample_id': ids[i], 'dataset': meta.dataset[i], 'attack_macro': meta.attack_macro[i],
                         **{f'E_{k}': float((t ** 2).sum()) for k, t in zip(('LL', 'LH', 'HL', 'HH'), (A, Rr, Cc, D))}})
        axes[0, 0].set_title('canonical face', fontsize=7)
        fig.suptitle('F02  Representative Haar decompositions (deterministic hash rule, not hand-picked)', fontsize=8.5)
        fig.tight_layout()
        R.save('F02_wavelet_decomposition_examples', 'wavelet decompositions', fig, pd.DataFrame(rows), 'representatives (protocol samples.representatives)',
               restricted=True, note='Contains dataset face imagery: kept on the research host and the local workstation; excluded from git.')
    else:
        R.unavailable('F02_wavelet_decomposition_examples', 'wavelet decompositions', 'representative image bundle not produced')

    # F03 live vs spoof HF energy (video level), violin + box
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.0))
    pdat = []
    for ax, (f, lab) in zip(axes, (('HF_ratio_centered', 'Haar HF energy fraction (DC removed)'), ('log_E_HF', 'log10 Haar HF energy'),
                                   ('HF_ratio_orig', 'Haar HF energy fraction (original RGB)'))):
        groups, labels, cols = [], [], []
        for ds in DS:
            for lb in (0, 1):
                x = v[(v.dataset == ds) & (v.label_binary == lb)][f].dropna().values
                groups.append(x)
                labels.append(f"{DSN[ds].split('-')[0]}\n{'live' if lb == 0 else 'spoof'}")
                cols.append(LIVE if lb == 0 else SPOOF)
                pdat += [{'feature': f, 'dataset': ds, 'label_binary': lb, 'value': val} for val in x]
        parts = ax.violinplot(groups, showextrema=False, widths=0.8)
        for p, c in zip(parts['bodies'], cols):
            p.set_facecolor(c)
            p.set_alpha(0.35)
        _box(ax, groups, labels, cols, lab)
        ax.tick_params(axis='x', labelsize=6.5)
        if 'ratio' in f:
            ax.set_yscale('log')
    fig.suptitle('F03  Video-level Haar HF energy, bona fide vs spoof within each TRAIN dataset', fontsize=9.5)
    fig.tight_layout()
    R.save('F03_live_spoof_HF_energy_distribution', 'live/spoof HF energy', fig, pd.DataFrame(pdat), 'frequency/video_features.parquet')

    # F04 dataset-wise ECDFs
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.8))
    pdat = []
    for ax, (f, lab) in zip(axes, (('fft_centroid', 'spectral centroid (cyc/px)'), ('fft_B4_frac', 'power fraction (1/4,1/2] cyc/px'),
                                   ('fft_slope', 'radial spectral slope'), ('hp_rms', 'high-pass RMS'))):
        for i, ds in enumerate(DS):
            for lb, ls in ((0, '-'), (1, '--')):
                x = np.sort(v[(v.dataset == ds) & (v.label_binary == lb)][f].dropna().values)
                y = np.arange(1, len(x) + 1) / len(x)
                ax.plot(x, y, ls, color=CAT[[0, 2, 6][i]], lw=1.4, label=f"{DSN[ds]} {'live' if lb == 0 else 'spoof'}")
                pdat += [{'feature': f, 'dataset': ds, 'label_binary': lb, 'value': a, 'ecdf': b} for a, b in zip(x, y)]
        ax.set_xlabel(lab)
        ax.set_ylabel('ECDF (videos)')
        if f == 'fft_B4_frac':
            ax.set_xscale('log')
    axes[-1].legend(loc='lower right', fontsize=6.5)
    fig.suptitle('F04  Empirical CDFs of Fourier / high-pass features by dataset (solid = bona fide, dashed = spoof)', fontsize=9.5)
    fig.tight_layout()
    R.save('F04_datasetwise_frequency_distribution', 'dataset-wise frequency ECDF', fig, pd.DataFrame(pdat), 'frequency/video_features.parquet')

    # F05 attack-wise wavelet energy
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.4))
    pdat = []
    for r, (f, lab) in enumerate((('HF_ratio_centered', 'HF fraction (DC removed)'), ('HH_over_HF', 'HH share of HF energy'))):
        for ax, ds in zip(axes[r], DS):
            s = v[v.dataset == ds].copy()
            order = ['live'] + sorted(set(s.attack_macro) - {'live'})
            groups = [s[s.attack_macro == m][f].dropna().values for m in order]
            _box(ax, groups, order, [LIVE] + [SPOOF] * (len(order) - 1), lab)
            ax.tick_params(axis='x', rotation=30, labelsize=7)
            ax.set_title(DSN[ds])
            if r == 0:
                ax.set_yscale('log')
            for m, g in zip(order, groups):
                pdat += [{'feature': f, 'dataset': ds, 'attack_macro': m, 'value': x} for x in g]
    fig.suptitle('F05  Attack-macro Haar energy within each dataset (video level; box = IQR, whiskers 1.5 IQR)', fontsize=9.5)
    fig.tight_layout()
    R.save('F05_attackwise_wavelet_energy', 'attack-wise wavelet energy', fig, pd.DataFrame(pdat), 'frequency/video_features.parquet')

    # F06 raw attack heatmap of Cliff's delta
    t7 = T('T07_raw_attack_statistics')
    e7 = t7[t7.record == 'effect_vs_within_dataset_live'].copy()
    feats = ['HF_ratio_centered', 'log_E_HF', 'LH_over_LHplusHL', 'HH_over_HF', 'fft_centroid', 'fft_B4_frac', 'fft_slope', 'fft_entropy',
             'hp_rms', 'hp_kurtosis', 'LL_std_centered']
    e7['row'] = e7.dataset.map(DSN) + ' : ' + e7.attack_raw.astype(str)
    piv = e7.pivot_table(index='row', columns='feature', values='cliffs_delta', dropna=False).reindex(columns=feats)
    q = e7.pivot_table(index='row', columns='feature', values='q_bh', dropna=False).reindex(index=piv.index, columns=feats)
    fig, ax = plt.subplots(figsize=(8.5, 0.28 * len(piv) + 1.6))
    im = ax.imshow(piv.values, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    ax.set_xticks(range(len(feats)), feats, rotation=40, ha='right')
    ax.set_yticks(range(len(piv)), piv.index, fontsize=7)
    ax.grid(False)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            if q.values[i, j] < 0.05:
                ax.text(j, i, '*', ha='center', va='center', color=INK, fontsize=8)
    fig.colorbar(im, ax=ax, label="Cliff's delta (attack vs within-dataset live)", shrink=0.8)
    ax.set_title('F06  Raw attack types vs bona fide (* BH q < 0.05, group-level test; blank = insufficient support)')
    fig.tight_layout()
    R.save('F06_raw_attack_frequency_heatmap', 'raw attack heatmap', fig, e7[['dataset', 'attack_raw', 'feature', 'cliffs_delta', 'ci_low', 'ci_high', 'q_bh', 'support']],
           'tables/T07_raw_attack_statistics.csv')

    # F07 radial spectra with bands
    t8 = T('T08_radial_spectral_statistics')
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.4), sharex=True)
    for r, arr in enumerate(('fft_radial_frac', 'fftw_radial_frac')):
        for ax, ds in zip(axes[r], DS):
            for lb, c in ((0, LIVE), (1, SPOOF)):
                s = t8[(t8.array == arr) & (t8.dataset == ds) & (t8.label_binary == lb)].sort_values('bin')
                x = (s.bin_low_cyc_per_px + s.bin_high_cyc_per_px) / 2
                ax.plot(x, s['mean'], color=c, lw=1.5, label='live' if lb == 0 else 'spoof')
                ax.fill_between(x, s.ci_low, s.ci_high, color=c, alpha=0.25, lw=0)
            ax.set_yscale('log')
            ax.set_title(f"{DSN[ds]} ({'unwindowed' if r == 0 else 'Hann-windowed'})")
            ax.set_ylabel('fraction of non-DC power')
            if r == 1:
                ax.set_xlabel('radial frequency (cycles/pixel)')
    axes[0, 0].legend()
    fig.suptitle('F07  Radial power spectra (video mean, 95% cluster-bootstrap band)', fontsize=9.5)
    fig.tight_layout()
    R.save('F07_radial_power_spectra', 'radial spectra', fig, t8[t8.array.isin(['fft_radial_frac', 'fftw_radial_frac'])], 'tables/T08_radial_spectral_statistics.csv')

    # F08 directional spectra
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.9), sharey=True)
    s8 = t8[t8.array == 'fft_orient_frac']
    centres = (np.arange(8) + 0.5) * 180 / 8
    for ax, ds in zip(axes, DS):
        for lb, c in ((0, LIVE), (1, SPOOF)):
            s = s8[(s8.dataset == ds) & (s8.label_binary == lb)].sort_values('bin')
            ax.errorbar(centres, s['mean'], yerr=[s['mean'] - s.ci_low, s.ci_high - s['mean']], color=c, marker='o', ms=4, lw=1.5, capsize=2,
                        label='live' if lb == 0 else 'spoof')
        ax.set_xticks([0, 45, 90, 135, 180])
        ax.set_xlabel('orientation of frequency vector (deg; 0 = along fx)')
        ax.set_title(DSN[ds])
    axes[0].set_ylabel('fraction of power (0 < r <= 0.5)')
    axes[0].legend()
    fig.suptitle('F08  Directional power spectra (8 orientation bins, 95% cluster-bootstrap CI)', fontsize=9.5)
    fig.tight_layout()
    R.save('F08_directional_power_spectra', 'directional spectra', fig, s8, 'tables/T08_radial_spectral_statistics.csv')

    # F09 DC removal effect
    cc = pd.read_csv(run / 'frequency/covariate_correlations.csv')
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for i, ds in enumerate(DS):
        s = v[v.dataset == ds]
        axes[0].scatter(s.HF_ratio_orig, s.HF_ratio_centered, s=6, alpha=0.5, color=CAT[[0, 2, 6][i]], label=DSN[ds], edgecolors='none')
    lim = [min(v.HF_ratio_orig.min(), v.HF_ratio_centered.min()), max(v.HF_ratio_orig.max(), v.HF_ratio_centered.max())]
    axes[0].plot(lim, lim, color=INK2, lw=0.8, ls=':')
    axes[0].set_xscale('log')
    axes[0].set_yscale('log')
    axes[0].set_xlabel('HF fraction, original RGB (DC included)')
    axes[0].set_ylabel('HF fraction, per-channel mean removed')
    axes[0].legend(markerscale=2)
    sel = cc[(cc.covariate == 'luma_mean') & (cc.label == 'both') & cc.feature.isin(['HF_ratio_orig', 'HF_ratio_centered', 'log_E_HF'])]
    piv = sel.pivot(index='dataset', columns='feature', values='spearman_rho').reindex(list(DS) + ['ALL'])
    x = np.arange(len(piv))
    for j, f in enumerate(['HF_ratio_orig', 'HF_ratio_centered', 'log_E_HF']):
        axes[1].bar(x + (j - 1) * 0.26, piv[f], width=0.24, color=CAT[[1, 0, 2][j]], label=f)
    axes[1].axhline(0, color='#c2c2c2', lw=0.8)
    axes[1].set_xticks(x, [DSN.get(i, 'all') for i in piv.index])
    axes[1].set_ylabel('Spearman rho with mean luma (videos)')
    axes[1].legend(fontsize=6.5)
    fig.suptitle('F09  DC/brightness confounding of the original-RGB HF ratio', fontsize=9.5)
    fig.tight_layout()
    R.save('F09_DC_removal_effect', 'DC removal', fig, pd.concat([v[['dataset', 'video_id', 'label_binary', 'HF_ratio_orig', 'HF_ratio_centered', 'luma_mean']].assign(panel='a'),
                                                                 sel.assign(panel='b')], ignore_index=True), 'frequency/video_features.parquet; frequency/covariate_correlations.csv')

    # F10 high-pass statistics
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.9))
    pdat = []
    for ax, (f, lab) in zip(axes, (('hp_rms', 'HP RMS (normalized units)'), ('hp_kurtosis', 'HP excess kurtosis'), ('hp_energy_fraction', 'HP energy / centered energy'))):
        groups, labels, cols = [], [], []
        for ds in DS:
            for lb in (0, 1):
                x = v[(v.dataset == ds) & (v.label_binary == lb)][f].dropna().values
                groups.append(x)
                labels.append(f"{DSN[ds].split('-')[0]}\n{'live' if lb == 0 else 'spoof'}")
                cols.append(LIVE if lb == 0 else SPOOF)
                pdat += [{'feature': f, 'dataset': ds, 'label_binary': lb, 'value': val} for val in x]
        _box(ax, groups, labels, cols, lab)
        ax.tick_params(axis='x', labelsize=6.5)
        ax.set_yscale('log')
    fig.suptitle('F10  Production high-pass HP(x) = x - Gauss9x9(sigma 1.5) statistics (video level)', fontsize=9.5)
    fig.tight_layout()
    R.save('F10_highpass_statistics', 'high-pass statistics', fig, pd.DataFrame(pdat), 'frequency/video_features.parquet')

    # F11 probe AUC
    t10 = T('T10_subband_probe_results')
    t11 = T('T11_probe_fold_details')
    rng = t11.groupby(['model', 'rep', 'variant', 'scope']).auc.agg(auc_fold_min='min', auc_fold_max='max').reset_index()
    t10 = t10.merge(rng, on=['model', 'rep', 'variant', 'scope'], how='left')
    reps = ['R0', 'R1', 'R2', 'R3', 'R4', 'R5', 'R6', 'R7', 'R8']
    rn = {'R0': 'RGB', 'R1': 'LL', 'R2': 'LH', 'R3': 'HL', 'R4': 'HH', 'R5': 'HF', 'R6': 'all Haar', 'R7': 'Fourier', 'R8': 'high-pass'}
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.0), sharey=True)
    for ax, sc in zip(axes, ['pooled_3_datasets', 'within_casia_fasd', 'within_msu_mfsd', 'within_siwmv2']):
        for j, (mdl, var, c, off) in enumerate((('lr', 'full', CAT[0], -0.3), ('lr', 'pca15', CAT[2], -0.1), ('mlp', 'full', CAT[1], 0.1), ('mlp', 'pca15', CAT[3], 0.3))):
            s = t10[(t10.scope == sc) & (t10.model == mdl) & (t10.variant == var)].set_index('rep').reindex(reps)
            ax.errorbar(np.arange(9) + off, s.auc_mean, yerr=[s.auc_mean - s.auc_fold_min, s.auc_fold_max - s.auc_mean], fmt='o', ms=3.5, color=c, lw=1, capsize=1.5,
                        label=f'{mdl.upper()} {"dim-matched PCA15" if var == "pca15" else "full"}')
        ax.axhline(0.5, color='#c2c2c2', lw=0.8, ls='--')
        ax.set_xticks(range(9), [rn[r] for r in reps], rotation=45, ha='right')
        ax.set_title(sc.replace('_', ' ').replace('within ', 'within ').replace('pooled 3 datasets', 'pooled (3 datasets)'))
    axes[0].set_ylabel('ROC-AUC (mean; bar = fold min-max,\n5 group folds x 3 seeds)')
    axes[0].legend(fontsize=6, loc='lower left')
    fig.suptitle('F11  Diagnostic subband probes, TRAIN-only group-aware CV (not production detectors)', fontsize=9.5)
    fig.tight_layout()
    R.save('F11_subband_probe_AUC', 'probe AUC', fig, t10, 'tables/T10_subband_probe_results.csv')

    # F12 cross-domain
    t12 = T('T12_probe_cross_domain_results')
    lodo = t12[(t12.model == 'lr') & (t12.variant == 'full') & t12.direction.str.startswith('LODO')]
    piv = lodo.pivot(index='rep', columns='direction', values='auc_mean').reindex(reps)
    within = t10[(t10.model == 'lr') & (t10.variant == 'full')].pivot(index='rep', columns='scope', values='auc_mean').reindex(reps)
    dsid = t12[t12.direction == 'DATASET_IDENTITY_3class_groupCV'].set_index('rep').reindex(reps)
    mat = pd.concat([within[[f'within_{d}' for d in DS]].rename(columns=lambda c: 'within ' + DSN[c[7:]]),
                     piv.rename(columns=lambda c: 'LODO -> ' + DSN[c.split('test_')[1]]),
                     dsid[['auc_mean']].rename(columns={'auc_mean': 'dataset-ID AUC'})], axis=1)
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    im = ax.imshow(mat.values, cmap='RdBu_r', vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(range(mat.shape[1]), mat.columns, rotation=35, ha='right')
    ax.set_yticks(range(9), [f'{r} {rn[r]}' for r in reps])
    ax.grid(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f'{mat.values[i, j]:.2f}', ha='center', va='center', fontsize=6.5, color=INK)
    fig.colorbar(im, ax=ax, label='AUC (LR probe)', shrink=0.8)
    ax.set_title('F12  Within-dataset vs leave-one-TRAIN-domain-out AUC and dataset-identity AUC (shortcut indicator)')
    fig.tight_layout()
    R.save('F12_subband_probe_cross_domain', 'probe cross-domain', fig, mat.reset_index(), 'tables/T10/T12')

    # F13 basis comparison
    t14 = T('T14_wavelet_basis_comparison').set_index('basis').reindex(['haar', 'db2', 'db4', 'sym4', 'coif1'])
    fig, axes = plt.subplots(1, 5, figsize=(13, 2.8))
    panels = [('ptwt_reflect_coef_energy_ratio_mean', 'coef / image energy\n(reflect, level 1)'),
              ('linf_gain_sum_abs_atoms', 'L_inf gain per unit alpha\n(level 1, periodization)'),
              ('block2x2_mean_drift_gain', '2x2 block-mean drift gain\nper unit alpha (LL locked)'),
              ('runtime_fwd_ms_per_image_median', 'ptwt fwd ms / image\n(CPU, 8 threads)'),
              ('basis_probe_auc_mean', 'energy-fraction probe AUC\n(pooled, dim 6)')]
    for ax, (c, lab) in zip(axes, panels):
        ax.bar(range(5), t14[c], color=CAT[0], width=0.65)
        ax.set_xticks(range(5), t14.index)
        ax.set_title(lab, fontsize=8)
        if c == 'basis_probe_auc_mean':
            ax.set_ylim(0.5, 1)
    fig.suptitle('F13  Wavelet basis comparison (exploratory; production Haar unchanged)', fontsize=9.5)
    fig.tight_layout()
    R.save('F13_wavelet_basis_comparison', 'basis comparison', fig, t14[[p for p, _ in panels]].reset_index(), 'tables/T14_wavelet_basis_comparison.csv')

    # F14 level comparison
    t15 = T('T15_decomposition_level_comparison')
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.9))
    for i, b in enumerate(['haar', 'db2', 'db4', 'sym4', 'coif1']):
        s = t15[t15.basis == b].sort_values('level')
        axes[0].plot(s.level, s.lib_mean_unreachable_fraction, marker='o', color=CAT[i], lw=1.5, ms=4, label=b)
        axes[1].plot(s.level, s.linf_gain_sum_abs_atoms, marker='o', color=CAT[i], lw=1.5, ms=4)
        axes[2].plot(s.level, s.editable_detail_energy_frac_median_live, marker='o', color=CAT[i], lw=1.5, ms=4)
    axes[0].set_ylabel('mean unreachable energy fraction\n(final approx locked, library)')
    axes[1].set_ylabel('L_inf gain (x alpha)')
    axes[2].set_ylabel('editable detail energy fraction\n(median live video, DC removed)')
    for ax in axes:
        ax.set_xlabel('decomposition level')
        ax.set_xticks([1, 2, 3])
    axes[0].legend()
    fig.suptitle('F14  Decomposition level: locked subspace shrinks, perturbation gain grows', fontsize=9.5)
    fig.tight_layout()
    R.save('F14_decomposition_level_comparison', 'level comparison', fig, t15, 'tables/T15_decomposition_level_comparison.csv')

    # F15 shift sensitivity: frozen circular measure (seam-contaminated) + seam-free measures
    t16 = T('T16_shift_sensitivity')
    order = ['haar', 'db2', 'db4', 'sym4', 'coif1']
    panels = [('periodization_circular_controlled', t16, 'A  frozen protocol: circular roll\n(includes wrap-seam artefact)')]
    ph = run / 'wavelet' / 'POSTHOC_shift_interior_only.csv'
    if ph.exists():
        panels.append(('periodization_circular_interior_only', pd.read_csv(ph), 'B  POST-HOC: same roll, seam/border\ncoefficients excluded'))
    fig, axes = plt.subplots(1, len(panels) + 1, figsize=(4.0 * (len(panels) + 1), 3.3), sharey=False)
    fdat = []
    for ax, (mode, df, ttl) in zip(axes, panels):
        s = df[df['mode'] == mode].groupby(['basis', 'level']).rel_change_detail_energy_mean.mean().unstack('level').reindex(order)
        for j, lv in enumerate((1, 2, 3)):
            ax.bar(np.arange(5) + (j - 1) * 0.26, s[lv], width=0.24, color=CAT[j], label=f'level {lv}')
        ax.set_xticks(range(5), s.index)
        ax.set_title(ttl, fontsize=8)
        fdat.append(s.stack().rename('rel_change_mean').reset_index().assign(mode=mode))
    axes[0].set_ylabel('mean |dE|/E of detail energy\n(mean over dx, dy, dxy 1-px shifts)')
    axes[0].legend(fontsize=7)
    s = t16[t16['mode'] == 'ptwt_reflect_crop248_production_compatible'].groupby('basis').rel_change_detail_energy_mean.mean().reindex(order)
    axes[-1].bar(np.arange(5), s.values, width=0.5, color=CAT[0])
    axes[-1].set_xticks(range(5), s.index)
    axes[-1].set_title(f'{"C" if len(panels) > 1 else "B"}  production-compatible: 248-px crop\nshifted by 1 px, ptwt reflect, level 1', fontsize=8)
    fdat.append(s.rename('rel_change_mean').reset_index().assign(level=1, mode='ptwt_reflect_crop248_production_compatible'))
    fig.suptitle('F15  Shift sensitivity of detail-band energy (96 TRAIN live backgrounds)', fontsize=9.5)
    fig.tight_layout()
    R.save('F15_wavelet_shift_sensitivity', 'shift sensitivity', fig, pd.concat(fdat, ignore_index=True), 'tables/T16_shift_sensitivity.csv + wavelet/POSTHOC_shift_interior_only.csv',
           note='panel B is a post-hoc diagnostic added after the frozen result was inspected (wrap-seam artefact)')

    # F16 residual library
    from .residuals import library
    lib = library()
    show = [it for it in lib if it['residual_id'] in ('constant_offset', 'color_cast', 'linear_gradient_h', 'gaussian_blob_lowfreq', 'oscillation_h_P4',
                                                      'oscillation_v_P2', 'oscillation_diag_P8', 'checkerboard', 'gabor_local', 'dog_local',
                                                      'beat_pattern', 'mixed_gradient_checker', 'white_noise_s42', 'lowpass_noise_s42',
                                                      'highpass_noise_s42', 'pink_noise_s42')]
    t17 = T('T17_ground_truth_residual_library').set_index('residual_id')
    fig, axes = plt.subplots(2, 8, figsize=(12, 3.6))
    for ax, it in zip(axes.ravel(), show):
        img = it['shape'][0][96:160, 96:160]
        ax.imshow(img, cmap='RdBu_r', vmin=-np.abs(img).max() - 1e-9, vmax=np.abs(img).max() + 1e-9)
        ax.set_title(f"{it['residual_id']}\nLL share {t17.loc[it['residual_id'], 'E_LL_frac']:.2f}", fontsize=6)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.suptitle('F16  Controlled residual library (central 64x64 crop of channel R; LL share = energy locked at gamma = 0)', fontsize=9)
    fig.tight_layout()
    R.save('F16_reference_residual_library', 'residual library', fig, t17.reset_index(), 'tables/T17_ground_truth_residual_library.csv')

    # F17 constrained approximation error
    cd = pd.read_parquet(run / 'approximation/coefficient_domain.parquet')
    s = cd[(cd.gamma == 0.0) & (cd.alpha == 0.15)].groupby(['family', 'magnitude_rms']).relative_squared_error.mean().unstack('magnitude_rms')
    s = s.sort_values(0.1)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for j, m in enumerate(s.columns):
        ax.barh(np.arange(len(s)) + (j - 1.5) * 0.2, s[m], height=0.18, color=CAT[j], label=f'RMS {m}')
    ax.set_yticks(range(len(s)), s.index, fontsize=7)
    ax.set_xlabel('relative squared error ||r_hat - r||^2 / ||r||^2 (exact optimum of the relaxation)')
    ax.legend(fontsize=7)
    ax.set_title('F17  Best achievable approximation under gamma = 0, alpha = 0.15 (coefficient-box relaxation)')
    fig.tight_layout()
    R.save('F17_constrained_approximation_error', 'approximation error', fig, s.reset_index(), 'approximation/coefficient_domain.parquet')

    # F18 gamma sensitivity, F19 budget sensitivity, F20 heatmap
    t19 = T('T19_gamma_sensitivity')
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.0))
    a = t19[(t19.family == 'ALL_LIBRARY')]
    for j, m in enumerate(sorted(a.magnitude_rms.unique())):
        s = a[a.magnitude_rms == m].sort_values('gamma')
        axes[0].plot(s.gamma, s.rel_err_mean, marker='o', ms=4, color=CAT[j], label=f'RMS {m}')
    axes[0].set_xscale('symlog', linthresh=0.01)
    axes[0].set_xlabel('gamma (0.5, 1.0 = labelled exploratory extension)')
    axes[0].set_ylabel('mean relative squared error (library)')
    axes[0].legend(fontsize=7)
    fam = t19[(t19.magnitude_rms == 0.1) & (t19.family.isin(['constant_offset', 'linear_gradient', 'gaussian_blob_lowfreq', 'pink_noise', 'white_noise', 'checkerboard']))]
    for j, f in enumerate(sorted(fam.family.unique())):
        s = fam[fam.family == f].sort_values('gamma')
        axes[1].plot(s.gamma, s.rel_err_mean, marker='o', ms=4, color=CAT[j], label=f)
    axes[1].set_xscale('symlog', linthresh=0.01)
    axes[1].set_xlabel('gamma')
    axes[1].set_ylabel('relative squared error (RMS 0.10)')
    axes[1].legend(fontsize=6.5)
    fig.suptitle('F18  Gamma sensitivity at alpha = 0.15 (LL budget = gamma x 0.05 per coefficient)', fontsize=9.5)
    fig.tight_layout()
    R.save('F18_gamma_sensitivity', 'gamma sensitivity', fig, t19, 'tables/T19_gamma_sensitivity.csv')

    t20 = T('T20_residual_budget_sensitivity')
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.0))
    a = t20[t20.family == 'ALL_LIBRARY']
    for j, m in enumerate(sorted(a.magnitude_rms.unique())):
        s = a[a.magnitude_rms == m].sort_values('alpha')
        axes[0].plot(s.alpha, s.rel_err_mean, marker='o', ms=4, color=CAT[j], label=f'RMS {m}')
    axes[0].axvline(0.15, color=INK2, lw=0.8, ls=':')
    axes[0].set_xscale('log')
    axes[0].set_xlabel('alpha (> 0.15 = labelled exploratory extension)')
    axes[0].set_ylabel('mean relative squared error (library)')
    axes[0].legend(fontsize=7)
    fam = t20[(t20.magnitude_rms == 0.3)]
    fam = fam[fam.family.isin(['white_noise', 'highpass_noise', 'checkerboard', 'oscillation_v', 'gabor_local', 'beat_pattern'])]
    for j, f in enumerate(sorted(fam.family.unique())):
        s = fam[fam.family == f].sort_values('alpha')
        axes[1].plot(s.alpha, s.rel_err_mean, marker='o', ms=4, color=CAT[j], label=f)
    axes[1].axvline(0.15, color=INK2, lw=0.8, ls=':')
    axes[1].set_xscale('log')
    axes[1].set_xlabel('alpha')
    axes[1].set_ylabel('relative squared error (RMS 0.30)')
    axes[1].legend(fontsize=6.5)
    fig.suptitle('F19  HF budget (alpha) sensitivity at gamma = 0', fontsize=9.5)
    fig.tight_layout()
    R.save('F19_HF_budget_sensitivity', 'alpha sensitivity', fig, t20, 'tables/T20_residual_budget_sensitivity.csv')

    main = cd[cd.grid == 'MAIN_FROZEN_VALUES']
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3), sharey=True, constrained_layout=True)
    hd = []
    for pi, (ax, m) in enumerate(zip(axes, sorted(main.magnitude_rms.unique()))):
        p = main[main.magnitude_rms == m].groupby(['gamma', 'alpha']).relative_squared_error.mean().unstack('alpha')
        im = ax.imshow(p.values, cmap='Blues', vmin=0, vmax=1, origin='lower', aspect='auto')
        ax.set_xticks(range(p.shape[1]), p.columns)
        ax.set_yticks(range(p.shape[0]), p.index)
        ax.set_xlabel('alpha')
        if pi == 0:
            ax.set_ylabel('gamma')
        ax.grid(False)
        for i in range(p.shape[0]):
            for j in range(p.shape[1]):
                ax.text(j, i, f'{p.values[i, j]:.3f}', ha='center', va='center', fontsize=6.5, color='white' if p.values[i, j] > 0.55 else INK)
        ax.set_title(f'residual RMS {m}')
        hd.append(p.stack().rename('rel_err_mean').reset_index().assign(magnitude_rms=m))
    fig.colorbar(im, ax=axes, shrink=0.85, label='mean relative squared error')
    fig.suptitle('F20  Frozen gamma x curriculum-alpha grid: mean relative approximation error over the residual library', fontsize=9.5)
    R.save('F20_gamma_budget_error_heatmap', 'gamma x alpha heatmap', fig, pd.concat(hd), 'approximation/coefficient_domain.parquet')

    # F21 float vs clip vs uint8 ; F22 drift distribution
    t22 = T('T22_export_LL_drift')
    stages = ['native_float', 'clipped', 'uint8_png_decoded', 'REFERENCE_block_projection_float', 'REFERENCE_block_projection_uint8']
    sl = ['native float', 'clipped [-1,1]', 'uint8 / PNG', 'ref. projection (float)', 'ref. projection + uint8']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    FL0, FL1 = 1e-4, 1e-8
    for j, (res, lab) in enumerate((('worst_case_random_sign_s42', 'saturated random-sign residual'), ('white_noise_s42_rms0.10', 'white noise RMS 0.10'))):
        for k, g in enumerate((0.0, 0.10)):
            s = t22[(t22.residual == res) & (t22.gamma == g) & (t22.alpha == 0.15)].set_index('stage').reindex(stages)
            v = (s.block_mean_drift_max * 127.5).to_numpy()
            xs = np.arange(5) + (2 * j + k - 1.5) * 0.2
            axes[0].bar(xs, np.where(v > FL0, v, FL0), width=0.18, color=CAT[2 * j + k], label=f'{lab}, gamma={g}')
            for xx, vv in zip(xs, v):
                if vv <= FL0:
                    axes[0].text(xx, FL0 * 1.3, '~0', ha='center', va='bottom', fontsize=6, color=INK, rotation=90)
    axes[0].set_yscale('log')
    axes[0].set_ylim(FL0 * 0.8, 30)
    axes[0].axhline(0.10 * 0.05 / 2 * 127.5, color=INK2, ls='--', lw=0.8)
    axes[0].text(4.45, 0.10 * 0.05 / 2 * 127.5 * 1.2, 'gamma = 0.10 budget (0.32 LSB)', fontsize=6.5, ha='right', color=INK2)
    axes[0].set_xticks(range(5), sl, rotation=20, ha='right')
    axes[0].set_ylabel('max 2x2 block-mean drift (8-bit LSB)')
    axes[0].set_title('LL (block-mean) drift vs the target', fontsize=8.5)
    axes[0].legend(fontsize=6.3, loc='upper center', bbox_to_anchor=(0.5, -0.30), ncol=2, frameon=False)
    for j, (res, lab) in enumerate((('worst_case_random_sign_s42', 'saturated random-sign'), ('white_noise_s42_rms0.10', 'white noise RMS 0.10'))):
        s = t22[(t22.residual == res) & (t22.gamma == 0.0) & (t22.alpha == 0.15)].set_index('stage').reindex(stages)
        v = s.LL_rel_err_mean.to_numpy()
        xs = np.arange(5) + (j - 0.5) * 0.35
        axes[1].bar(xs, np.where(v > FL1, v, FL1), width=0.33, color=CAT[j], label=f'{lab}, gamma=0.0')
        for xx, vv in zip(xs, v):
            if vv <= FL1:
                axes[1].text(xx, FL1 * 1.5, '~0', ha='center', va='bottom', fontsize=6, color=INK, rotation=90)
    axes[1].set_yscale('log')
    axes[1].set_ylim(FL1 * 0.8, 0.3)
    axes[1].set_xticks(range(5), sl, rotation=20, ha='right')
    axes[1].set_ylabel('relative LL error ||dLL|| / ||LL_t||')
    axes[1].set_title('Relative LL error (mean over backgrounds)', fontsize=8.5)
    axes[1].legend(fontsize=6.3, loc='upper center', bbox_to_anchor=(0.5, -0.30), ncol=2, frameon=False)
    fig.suptitle('F21  LL preservation through clipping and uint8 export (alpha = 0.15; 96 TRAIN live backgrounds)\n'
                 '"~0" = below the axis floor (float round-off only); see T22 for exact values', fontsize=9)
    R.save('F21_float_vs_clipping_vs_uint8', 'export stages', fig, t22, 'tables/T22_export_LL_drift.csv')

    ex = pd.read_parquet(run / 'numerical/export_stages.parquet')
    fig, ax = plt.subplots(figsize=(7, 3.2))
    pdat = []
    for j, (st, lab) in enumerate((('uint8_png_decoded', 'uint8/PNG export'), ('clipped', 'clipped float'), ('REFERENCE_block_projection_uint8', 'ref. projection + uint8'))):
        x = ex[(ex.stage == st) & (ex.gamma == 0.0) & (ex.alpha == 0.15)].block_mean_drift_mean_abs.values * 127.5
        ax.hist(x, bins=40, color=CAT[j], alpha=0.6, label=lab)
        pdat += [{'stage': st, 'block_mean_drift_mean_abs_lsb': a} for a in x]
    for g in (0.02, 0.05, 0.10):
        ax.axvline(g * 0.05 / 2 * 127.5, color=INK2, ls=':', lw=0.8)
        ax.text(g * 0.05 / 2 * 127.5, ax.get_ylim()[1] * 0.9, f' max drift\n gamma={g}', fontsize=6, color=INK2)
    ax.set_xlabel('mean |2x2 block-mean drift| per image (8-bit LSB), gamma = 0, alpha = 0.15')
    ax.set_ylabel('count (background x residual)')
    ax.legend(fontsize=7)
    ax.set_title('F22  Post-export LL drift distribution vs the LL movement allowed by the gamma ablations')
    fig.tight_layout()
    R.save('F22_LL_drift_distribution', 'LL drift distribution', fig, pd.DataFrame(pdat), 'numerical/export_stages.parquet')

    t21 = T('T21_numerical_precision')
    s = t21[t21.metric.isin(['recon_max_abs', 'recon_max_abs_vs_float64_input', 'energy_rel_err', 'LL_redwt_max_abs_err', 'gamma=0.0 LL_redwt_max_abs_err_vs_target',
                              'gamma=0.0 x_hat_max_abs_diff', 'x_hat_max_abs_diff_vs_cpu_fp32'])].copy()
    s = s[s.source == 'train_live_backgrounds']
    s['label'] = s.precision + ' : ' + s.metric
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(s) + 1.2))
    lv = np.log10(s.value.clip(lower=1e-18).to_numpy())
    cols = [CAT[1] if 'STRESS' in p else CAT[0] for p in s.precision]
    ax.hlines(range(len(s)), -18.5, lv, color='#d9d9d9', lw=0.8)
    ax.scatter(lv, range(len(s)), c=cols, s=28, zorder=3)
    for yy, (vv, raw) in enumerate(zip(lv, s.value)):
        ax.text(vv + 0.25, yy, 'exactly 0' if raw == 0 else f'{raw:.1e}', va='center', fontsize=6, color=INK)
    ax.set_xlim(-18.5, 1.5)
    ax.set_yticks(range(len(s)), s.label, fontsize=6.5)
    ax.set_xlabel('log10(error) (normalized units; right = larger error; exact 0 drawn at -18)')
    ax.axvline(-5, color=INK2, ls='--', lw=0.8)
    ax.text(-5, len(s) - 0.5, ' D11 tolerance 1e-5', fontsize=6.5, color=INK2)
    ax.set_title('F23  Numerical precision paths (blue = production / reference, orange = exploratory low-precision stress)')
    fig.tight_layout()
    R.save('F23_numerical_precision_comparison', 'precision', fig, s, 'tables/T21_numerical_precision.csv')
    C.atomic_write_json(run / 'figures' / 'FIGURE_REGISTRY.json', {'figures': R.entries, 'utc': C.utc_now()})
    return R.entries


def representatives(run, reader, allow):
    """Deterministic representative frames (protocol samples.representatives) -> npz for F02 (restricted)."""
    rows = []
    for (ds, m), g in allow.groupby(['dataset', 'attack_macro']):
        v = min(g.video_id.unique(), key=lambda x: C.stable_rank('GPAT-P3|rep|', x))
        s = min(g[g.video_id == v].sample_id, key=lambda x: C.stable_rank('GPAT-P3|repframe|', x))
        rows.append((ds, m, s))
    order = {'live': 0}
    rows.sort(key=lambda r: (r[0], order.get(r[1], 1), r[1]))
    rows = [r for r in rows if r[1] == 'live'] + [r for r in rows if r[1] != 'live']
    rows = sorted(rows, key=lambda r: (DS.index(r[0]), order.get(r[1], 1), r[1]))
    pick = []
    for ds in DS:
        rr = [r for r in rows if r[0] == ds]
        pick += rr[:2]                                   # live + first spoof macro (alphabetical) per dataset
    imgs = np.stack([reader.read_uint8(s) for _, _, s in pick])
    C.atomic_save_npz(Path(run) / 'figures' / 'data' / 'F02_representatives.npz', sample_id=np.array([p[2] for p in pick]),
                      dataset=np.array([p[0] for p in pick]), attack_macro=np.array([p[1] for p in pick]), images=imgs)
