"""M11 scientific figures, rendered only from the exported CSV tables (spec 20: no value typed into a plot script;
spec 26: placeholder cells refused via plots.validate_plot_table). Needs matplotlib (gpat-m8-downstream lock pins
matplotlib 3.11.2); imported lazily so the metric stages stay stdlib-only.

  fig17_downstream_roc.png            ROC (FPR = BPCER, TPR = 1 - APCER, spoof positive), one panel per primary method,
                                      one curve per detector seed (no seed is singled out)
  fig17b_downstream_roc_E06b.png      the same for the E06b native secondary track, separately
  fig18_det_curve.png / fig18b_...    DET: APCER vs BPCER on normal-deviate axes; rates of exactly 0 or 1 cannot be
                                      drawn on that scale and are clipped to [DET_FLOOR, 1 - DET_FLOOR] (disclosed in
                                      the axis label)
  fig14/15/16_downstream_{acer,auc,eer}_bar.png   mean ± sample SD over the three seeds, primary table only;
  fig14b/15b/16b_..._E06b.png         the E06b secondary table
"""
from __future__ import annotations

import csv
import io
from pathlib import Path
from statistics import NormalDist

from . import plots as P

DET_FLOOR = 1e-3
SEED_STYLE = {"42": "-", "1337": "--", "2026": ":"}


def _rows(csv_bytes: bytes) -> list[dict]:
    return list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8"))))


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"svg.hashsalt": "gpatbench-m11", "font.size": 8})
    return plt


def _save(fig, path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    fig.savefig(path, dpi=150, metadata={"Software": None})


def _probit(x: float) -> float:
    return NormalDist().inv_cdf(min(max(x, DET_FLOOR), 1 - DET_FLOOR))


def curve_figures(curves_csv: bytes, methods: list[str], out: Path, *, suffix: str, title: str) -> list[str]:
    plt = _plt()
    rows = [r for r in _rows(curves_csv) if r["method_id"] in methods]
    P.validate_plot_table(rows, ["APCER", "BPCER", "FPR", "TPR"], template_mode=False)
    written = []
    for kind in ("roc", "det"):
        n = len(methods)
        cols = min(4, n)
        nrows = (n + cols - 1) // cols
        fig, axes = plt.subplots(nrows, cols, figsize=(3.2 * cols, 3.3 * nrows), squeeze=False, layout="constrained")
        for ax, m in zip([a for row in axes for a in row], methods):
            for seed, ls in SEED_STYLE.items():
                pts = sorted(((float(r["FPR"]), float(r["TPR"]), float(r["BPCER"]), float(r["APCER"]))
                              for r in rows if r["method_id"] == m and r["seed"] == seed))
                if not pts:
                    raise ValueError(f"no curve points for {m} seed {seed}")
                if kind == "roc":
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, color="black", lw=1, label=f"seed {seed}")
                else:
                    ax.plot([_probit(p[2]) for p in pts], [_probit(p[3]) for p in pts], ls, color="black", lw=1,
                            label=f"seed {seed}")
            ax.set_title(m)
            if kind == "roc":
                ax.set_xlim(0, 1), ax.set_ylim(0, 1)
                ax.set_xlabel("FPR = BPCER"), ax.set_ylabel("TPR = 1 - APCER")
                ax.plot([0, 1], [0, 1], color="0.7", lw=0.5)
            else:
                ticks = [0.001, 0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99, 0.999]
                ax.set_xticks([_probit(t) for t in ticks], [f"{t:g}" for t in ticks], rotation=90)
                ax.set_yticks([_probit(t) for t in ticks], [f"{t:g}" for t in ticks])
                ax.set_xlabel("BPCER")
                ax.set_ylabel("APCER")
            ax.legend(fontsize=6)
        for ax in [a for row in axes for a in row][n:]:
            ax.axis("off")
        fig.suptitle(f"{title} — {'ROC' if kind == 'roc' else 'DET'} (video level, ResNet-18, RAW-MATCHED)"
                     + ("" if kind == "roc" else f"\nnormal-deviate axes; rates of 0 or 1 clipped to {DET_FLOOR:g}"))
        name = f"fig17{suffix}_downstream_roc.png" if kind == "roc" else f"fig18{suffix}_det_curve.png"
        _save(fig, out / name)
        plt.close(fig)
        written.append(name)
    return written


def bar_figures(table_csv: bytes, out: Path, *, suffix: str, title: str) -> list[str]:
    plt = _plt()
    rows = _rows(table_csv)
    written = []
    for num, metric in (("14", "ACER"), ("15", "AUC"), ("16", "EER")):
        P.validate_plot_table(rows, [f"{metric}_mean", f"{metric}_sd"], template_mode=False)
        fig, ax = plt.subplots(figsize=(max(3.0, 0.7 * len(rows) + 1), 2.8), layout="constrained")
        x = list(range(len(rows)))
        ax.bar(x, [float(r[f"{metric}_mean"]) for r in rows], yerr=[float(r[f"{metric}_sd"]) for r in rows],
               color="0.6", edgecolor="black", capsize=3)
        ax.set_xticks(x, [r["method_id"] for r in rows])
        ax.set_ylabel(f"{metric} (mean ± sample SD, 3 seeds)")
        ax.set_title(title)
        name = f"fig{num}{suffix}_downstream_{metric.lower()}_bar.png"
        _save(fig, out / name)
        plt.close(fig)
        written.append(name)
    return written


def render_all(tables: dict[str, bytes], out: Path, *, primary: list[str], secondary: list[str]) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    w = curve_figures(tables["curves_roc_det_points.csv"], primary, out, suffix="", title="Primary comparison")
    w += curve_figures(tables["curves_roc_det_points.csv"], secondary, out, suffix="b",
                       title="E06b DSDG-NATIVE (B_NATIVE_FULL_SECONDARY, separate)")
    w += bar_figures(tables["T06_downstream_resnet18_video_primary.csv"], out, suffix="", title="Primary comparison")
    w += bar_figures(tables["T06b_downstream_resnet18_video_E06b_native_secondary.csv"], out, suffix="b",
                     title="E06b (separate secondary track)")
    return w
