"""Diagnostic figures for an Analysis (matplotlib; all CSVs are also written for R/ggplot)."""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .analysis import METRIC_LABELS, Analysis  # noqa: E402
from .config import Config  # noqa: E402

GREY, FRONT, BEST, IDEAL, REFINE = "#b5b5b5", "#2a6f97", "#d62828", "#111111", "#e09f3e"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, linewidth=0.5)


def objective_pairs(cfg: Config, a: Analysis, path: Path, show_ideal: bool = True) -> None:
    names = cfg.objective_names
    pairs = list(combinations(names, 2))
    fig, axes = plt.subplots(1, len(pairs), figsize=(4.6 * len(pairs), 4.2), squeeze=False)
    t, f = a.table, a.front
    best = a.recommendation["best"]["objectives"]
    ideal = {o.name: o.ideal for o in cfg.objectives}
    for ax, (x, y) in zip(axes[0], pairs):
        ax.scatter(t[x], t[y], s=6, c=GREY, alpha=0.5, lw=0, label="all trials")
        r = t[t["stage"] == "refine"] if "stage" in t else t.iloc[:0]
        if len(r):
            ax.scatter(r[x], r[y], s=8, c=REFINE, alpha=0.7, lw=0, label="refine stage")
        ax.scatter(f[x], f[y], s=12, c=FRONT, lw=0, label="Pareto front (3-D)")
        ax.scatter(best[x], best[y], s=90, facecolors="none", edgecolors=BEST, lw=2, label="compromise")
        if show_ideal:
            ax.scatter(ideal[x], ideal[y], s=90, marker="*", c=IDEAL, label="ideal")
        ax.set_xlabel(x); ax.set_ylabel(y); _style(ax)
    axes[0][0].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle("Objective space (projections of the full front)", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def parallel_front(cfg: Config, a: Analysis, path: Path) -> None:
    names = cfg.objective_names
    f = a.front
    cols = [f"n_{n}" for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(1.8 * len(names) + 2.5, 4.2))
    m = a.recommendation.get("selection_metric", "augCheb")
    vals = f[m].to_numpy()
    norm = plt.Normalize(vals.min(), vals.max())
    cmap = plt.get_cmap("viridis_r")
    for i in np.argsort(-vals):       # draw worst first, best on top
        ax.plot(x, f.loc[i, cols].to_numpy(float), color=cmap(norm(vals[i])), lw=0.7, alpha=0.6)
    ax.plot(x, f.loc[0, cols].to_numpy(float), color=BEST, lw=2.5, label="compromise")
    ax.set_xticks(x, names); ax.set_ylabel("normalised shortfall\n(0 = best on front, 1 = nadir)")
    ax.set_ylim(-0.03, 1.03); _style(ax); ax.legend(frameon=False, fontsize=8)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=ax, label=METRIC_LABELS[m])
    ax.set_title("Pareto front, normalised", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def parameters_vs_score(cfg: Config, a: Analysis, path: Path) -> None:
    ps = cfg.param_names
    fig, axes = plt.subplots(1, len(ps), figsize=(3.8 * len(ps), 3.6), squeeze=False, sharey=True)
    t, f = a.table, a.front
    best = a.recommendation["best"]["parameters"]
    m = a.recommendation.get("selection_metric", "augCheb")
    ycap = np.quantile(t[m], 0.98)
    rng = np.random.default_rng(0)
    for ax, p in zip(axes[0], ps):
        q = next(q for q in cfg.parameters if q.name == p)
        # discrete parameters with few levels: jitter x by +-20 % of a step so stacked trials stay visible
        step = (q.step or 1) if q.discrete else None
        few = step is not None and not q.log and (q.high - q.low) / step <= 40

        def x(frame):
            v = frame[p].to_numpy(float)
            return v + rng.uniform(-0.2, 0.2, len(v)) * step if few else v

        ax.scatter(x(t), t[m].clip(upper=ycap), s=6, c=GREY, alpha=0.5, lw=0)
        r = t[t["stage"] == "refine"] if "stage" in t else t.iloc[:0]
        if len(r):
            ax.scatter(x(r), r[m].clip(upper=ycap), s=8, c=REFINE, alpha=0.7, lw=0)
        ax.scatter(x(f), f[m], s=12, c=FRONT, lw=0)
        ax.axvline(best[p], color=BEST, lw=1.2, ls="--")
        if q.log:
            ax.set_xscale("log")
        ax.set_xlabel(p); _style(ax)
    axes[0][0].set_ylabel(f"{METRIC_LABELS[m]}\n(lower = better compromise)")
    fig.suptitle("Where the good compromises are in parameter space", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def convergence(a: Analysis, path: Path) -> None:
    c = a.convergence
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    m = a.recommendation.get("selection_metric", "augCheb")
    axes[0].plot(c["n_trials"], c[f"best_{m}"], color=FRONT)
    axes[0].set_ylabel(f"best {METRIC_LABELS[m]}")
    axes[1].plot(c["n_trials"], c["hypervolume"], color=FRONT)
    axes[1].set_ylabel("hypervolume (normalised)")
    n_pre = int((a.table["stage"] != "refine").sum()) if "stage" in a.table else len(a.table)
    for ax in axes:
        ax.set_xlabel("completed trials"); _style(ax)
        if n_pre < len(a.table):
            ax.axvline(n_pre, color=REFINE, ls="--", lw=1)
            ax.text(n_pre, ax.get_ylim()[1], " refine", color=REFINE, va="top", fontsize=8)
    fig.suptitle("Convergence (plateaus => more trials unlikely to help)", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def all_plots(cfg: Config, a: Analysis, outdir: Path) -> None:
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    objective_pairs(cfg, a, outdir / "objective_pairs.png")
    parallel_front(cfg, a, outdir / "pareto_parallel.png")
    parameters_vs_score(cfg, a, outdir / "parameters_vs_score.png")
    convergence(a, outdir / "convergence.png")
