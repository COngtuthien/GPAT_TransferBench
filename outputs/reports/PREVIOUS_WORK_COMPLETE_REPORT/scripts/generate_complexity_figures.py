"""Figures F32-F36 from the complexity registry (tables T35-T38), merged into figures/figure_manifest.json.

Run standalone after collect_verified_results.py, or through generate_figures.py, which calls complexity_figures().
Not-applicable values are written as text and never drawn as zero-length bars. SVG output is deterministic
(fixed hash salt, no date metadata), so rebuilding does not churn unchanged figures.
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from complexity_tables import OUT, load

INK, MUTED, GRID = '#17364a', '#455d70', '#d7e2e9'
BLUE, ORANGE, TEAL = '#245b82', '#b65820', '#258475'
LABEL = {'E03': 'E03 STDN', 'E04': 'E04* Physics-STD', 'E05': 'E05 PCGAN', 'E06c': 'E06c DSDG-BIN-IDFREE',
         'E06b': 'E06b DSDG-NATIVE (B)', 'SHARED': 'ResNet-18 detector'}
NA_TEXT = [('E00 Real-only', 'N/A: no generator'), ('E01 FAS-Aug', 'N/A: non-neural (0 learned parameters; '
                                                                    'compute not counted)'),
           ('E02 FreqSub', 'N/A: non-neural (0 learned parameters; FFT compute not counted)')]
STYLE = {'figure.facecolor': 'white', 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10,
         'axes.titleweight': 'bold', 'axes.labelcolor': '#263e50', 'svg.fonttype': 'none',
         'svg.hashsalt': 'gpat-cpx-1'}


def rows():
    res = load()
    gen = {r['method_id']: r for r in res['rows'] if r['role'] == 'generation_forward'}
    order = ['E03', 'E04', 'E05', 'E06c', 'E06b']
    return res, [gen[m] for m in order], next(r for r in res['rows'] if r['method_id'] == 'SHARED')


def na_panel(ax):
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(-.5, len(NA_TEXT) - .5)
    for y, (m, text) in enumerate(reversed(NA_TEXT)):
        ax.text(0, y, m, ha='left', va='center', color=INK, fontweight='bold', fontsize=9)
        ax.text(.25, y, text, ha='left', va='center', color=MUTED, fontsize=9, style='italic')


def hbars(ax, labels, series, unit, fmt):
    """Horizontal grouped bars on one axis; each value is labelled directly."""
    y = np.arange(len(labels))[::-1]
    h = .78 / len(series)
    top = max(v for _, vals, _ in series for v in vals)
    for j, (name, vals, color) in enumerate(series):
        pos = y + (len(series) - 1) / 2 * h - j * h
        ax.barh(pos, vals, h * .92, color=color, label=name)
        for p, v in zip(pos, vals):
            ax.text(v + top * .01, p, fmt(v), va='center', ha='left', fontsize=8, color=INK)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, top * 1.18)
    ax.set_xlabel(unit)
    ax.grid(axis='x', color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    if len(series) > 1:
        ax.legend(loc='lower right', fontsize=8, frameon=False)


def figure(height=4.6):
    fig = plt.figure(figsize=(9, height))
    gs = fig.add_gridspec(2, 1, height_ratios=[5, 1.25], hspace=.25)
    return fig, fig.add_subplot(gs[0]), fig.add_subplot(gs[1])


def complexity_figures(manifest):
    tables = json.loads((OUT / 'tables/table_manifest.json').read_text())
    _, gen, det = rows()
    labels = [LABEL[r['method_id']] for r in gen] + [LABEL['SHARED']]
    every = gen + [det]
    for key in [k for k in manifest if int(k[1:]) >= 32]:
        del manifest[key]

    def save(i, title, caption, sources, fig, panels=False):
        key = f'F{i:02}'
        fig.suptitle(title, fontsize=15, fontweight='bold', color=INK)
        if panels:
            fig.tight_layout(rect=(0, 0, 1, .965))
        paths = {ext: f'figures/{ext}/{key}.{ext}' for ext in ('png', 'svg')}
        for ext, path in paths.items():
            fig.savefig(OUT / path, dpi=300, bbox_inches='tight', pad_inches=.15,
                        metadata={'Date': None} if ext == 'svg' else None)
        manifest[key] = {'title': title, 'caption': caption, 'tables': sources, 'files': paths,
                         'source_paths': sorted({p for s in sources for p in tables[s]['source_paths']})}
        plt.close(fig)

    with plt.rc_context(STYLE):
        fig, ax, na = figure()
        hbars(ax, labels, [('Parameters (M)', [r['params_total'] / 1e6 for r in every], BLUE)], 'Parameters (millions)',
              lambda v: f'{v:.3f} M')
        ax.get_yticklabels()[-1].set_fontstyle('italic')
        na_panel(na)
        save(32, 'Learned generator and detector parameters',
             'Parameters of the network executed for one synthetic image (E05: encoder plus generator) and of the '
             'shared ResNet-18 detector. Training-only discriminators and auxiliary networks are excluded (T37). '
             'E00 has no generator; E01 and E02 have no learned parameters and their compute is not counted.',
             ['T35'], fig)

        fig, ax, na = figure()
        hbars(ax, labels, [('MACs (G)', [r['macs'] / 1e9 for r in every], BLUE),
                           ('FLOPs (G)', [r['flops'] / 1e9 for r in every], ORANGE)],
              'Billions per image (batch size 1)', lambda v: f'{v:.2f}')
        na_panel(na)
        save(33, 'MACs and FLOPs per generated image',
             'One generation forward per synthetic image under GPAT-CPX-1, and one detector forward per 224 x 224 '
             'frame. FLOPs = 2 x MACs + bias + all non-contraction arithmetic. N/A rows are not counted and are not '
             'zero.', ['T35'], fig)

        fig, ax, na = figure()
        hbars(ax, labels, [('FP32 (MB)', [r['fp32_bytes'] / 1e6 for r in every], BLUE),
                           ('FP16 (MB)', [r['fp16_bytes'] / 1e6 for r in every], TEAL)],
              'Weight size (MB, 1 MB = 1,000,000 bytes)', lambda v: f'{v:.2f}')
        na_panel(na)
        save(34, 'Standardised model weight size',
             'Parameter storage at 4 bytes (FP32) and 2 bytes (FP16) per parameter. Buffers and checkpoint files are '
             'excluded; checkpoint file sizes are reference values in T40 and are not weight sizes.', ['T35', 'T40'],
             fig)

        fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
        glabels = [LABEL[r['method_id']] for r in gen]
        for ax, (name, key, color) in zip(axs, [('Parameters', 'params_total', BLUE), ('FLOPs', 'flops', ORANGE)]):
            ratios = [r[key] / det[key] for r in gen]
            hbars(ax, glabels, [(name, ratios, color)], f'{name} relative to the detector (x)', lambda v: f'{v:.2f}x')
            ax.axvline(1, color=MUTED, linewidth=1, linestyle='--')
            ax.set_title({'Parameters': 'Parameter ratio', 'FLOPs': 'FLOPs ratio'}[name], fontsize=10, color=INK)
        save(35, 'Generator relative to the downstream detector',
             'Ratios of the generation network to the shared ResNet-18 detector (dashed line = 1). The generator runs '
             'once per synthetic image offline; the detector runs on every training and evaluation frame. The ratio '
             'is architectural only and does not predict runtime.', ['T35'], fig, panels=True)

        fig, axs = plt.subplots(1, 2, figsize=(9.8, 4.1), sharey=True, gridspec_kw={'width_ratios': [1, 1.5]})
        share = [r['flops_contraction'] / r['flops'] * 100 for r in every]
        y = np.arange(len(every))[::-1]
        axs[0].barh(y, share, .62, color=BLUE)
        for p, v in zip(y, share):
            axs[0].text(v + 1.5, p, f'{v:.2f}%', va='center', fontsize=8, color=INK)
        axs[0].set_xlim(0, 115)
        axs[0].set_yticks(y, [LABEL[r['method_id']] for r in every])
        axs[0].set_xlabel('Contraction share of FLOPs (%)')
        axs[0].set_title('Contractions (2 x MACs)', fontsize=10, color=INK)
        axs[0].grid(axis='x', color=GRID, linewidth=.8)
        other = [(r['flops'] - r['flops_contraction']) / 1e6 for r in every]
        axs[1].barh(y, other, .62, color=ORANGE)
        for p, v in zip(y, other):
            axs[1].text(v + max(other) * .01, p, f'{v:.1f}', va='center', fontsize=8, color=INK)
        axs[1].set_xlim(0, max(other) * 1.16)
        axs[1].set_xlabel('Non-contraction FLOPs (millions)')
        axs[1].set_title('Bias, normalisation, activation, other', fontsize=10, color=INK)
        axs[1].grid(axis='x', color=GRID, linewidth=.8)
        for ax in axs:
            ax.set_axisbelow(True)
        save(36, 'Where the FLOPs are',
             'Left: share of FLOPs in convolution, transposed convolution, matrix-product and FIR contractions. '
             'Right: all remaining arithmetic per generation forward and per detector forward. The per-category '
             'split is in T38.', ['T35', 'T38'], fig, panels=True)
    return manifest


def main():
    path = OUT / 'figures/figure_manifest.json'
    manifest = json.loads(path.read_text())
    complexity_figures(manifest)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    print(sorted(k for k in manifest if int(k[1:]) >= 32))


if __name__ == '__main__':
    main()
