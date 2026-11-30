"""
ml_plots.py — charts for model performance (Group B2)

Colors: one fixed order for the three model families, a neutral gray for
"take every trade". Single y-axis per chart; two measures -> two panels.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

import ml

# Fixed categorical order (validated for color-vision deficiency)
COLORS = ["#2F6FB0", "#C2651A", "#7A4FB5"]
GRAY, INK, MUTED = "#8A8F98", "#15202B", "#4A5563"


def style():
    """Quiet axes: light grid, no top/right spines, readable sizes."""
    plt.rcParams.update({
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#B8B2A6", "axes.grid": True, "grid.color": "#E6E1D6",
        "grid.linewidth": 0.8, "axes.axisbelow": True, "font.size": 11,
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
    })


def _ax(ax, size=(7, 4)):
    return ax if ax is not None else plt.subplots(figsize=size)[1]


# ---------------------------------------------------------------- tuning

def plot_cv_scores(searches: dict, metric: str = "AUC", ax=None):
    """
    Every grid combination as a small dot; the chosen one as a large dot with
    a +/- 1 std whisker across the CV folds. Overlapping whiskers = no real winner.
    """
    ax = _ax(ax, (7, 0.9 + 0.8 * len(searches)))
    for i, (name, s) in enumerate(searches.items()):
        r = s.cv_results_
        y = len(searches) - 1 - i
        ax.scatter(r["mean_test_score"], np.full(len(r["mean_test_score"]), y),
                   s=22, color=GRAY, alpha=0.6, zorder=2)
        b = s.best_index_
        m, sd = r["mean_test_score"][b], r["std_test_score"][b]
        ax.errorbar(m, y, xerr=sd, fmt="o", ms=9, color=COLORS[i % 3], capsize=4,
                    lw=2, zorder=3, mec="white", mew=1.5)
        ax.text(m, y + 0.28, f"{m:.3f}", ha="center", fontsize=10, color=INK)
    ax.set_yticks(range(len(searches)))
    ax.set_yticklabels(list(searches)[::-1])
    ax.set_ylim(-0.6, len(searches) - 0.3)
    ax.set_xlabel(f"Cross-validated {metric} (gray = other grid points)")
    ax.set_title(f"Tuning: best {metric} per model, ±1 std across folds")
    ax.grid(axis="y", visible=False)
    return ax


# ---------------------------------------------------------------- method A

def plot_roc(models: dict, val: pd.DataFrame, ax=None):
    """ROC curve of each classifier on validation; the diagonal is guessing."""
    ax = _ax(ax, (5.5, 5))
    y = val["label"].astype(int)
    for i, (name, m) in enumerate(models.items()):
        p = ml.predict_p(m, val)
        fpr, tpr, _ = roc_curve(y, p)
        auc = ml.roc_auc_score(y, p)
        ax.plot(fpr, tpr, color=COLORS[i % 3], lw=2, label=f"{name} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color=GRAY, lw=1.2, label="guessing (0.500)")
    ax.set_xlabel("False positive rate (losers let through)")
    ax.set_ylabel("True positive rate (winners caught)")
    ax.set_title("Validation ROC curves")
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=10)
    return ax


def plot_calibration(scored: pd.DataFrame, bins: int = 5, ax=None):
    """
    Are the predicted win probabilities honest? Group trades by predicted p,
    compare the average prediction with the actual win rate in each group.
    """
    ax = _ax(ax, (5.5, 5))
    q = pd.qcut(scored["p"], bins, duplicates="drop")
    g = scored.groupby(q, observed=True).agg(pred=("p", "mean"), actual=("label", "mean"), n=("label", "size"))
    lo, hi = min(g["pred"].min(), g["actual"].min()) - 0.05, max(g["pred"].max(), g["actual"].max()) + 0.05
    ax.plot([lo, hi], [lo, hi], ls="--", color=GRAY, lw=1.2, label="perfectly calibrated")
    ax.plot(g["pred"], g["actual"], marker="o", ms=8, color=COLORS[0], lw=2, label="model")
    for _, r in g.iterrows():
        ax.annotate(f"n={int(r.n)}", (r.pred, r.actual), xytext=(6, -12), textcoords="offset points",
                    fontsize=9, color=MUTED)
    ax.set_xlabel("Average predicted win probability")
    ax.set_ylabel("Actual win rate")
    ax.set_title("Calibration (validation, by quintile)")
    ax.legend(loc="upper left", fontsize=10)
    return ax


# ---------------------------------------------------------------- both methods

def plot_score_buckets(scored: pd.DataFrame, score_col: str, bins: int = 5, ax=None, title=None):
    """
    The most direct test of a filter: sort trades by the model's score, split into
    equal-size groups, and show the average R in each. A useful score rises left to right.
    """
    ax = _ax(ax, (7, 4))
    q = pd.qcut(scored[score_col].rank(method="first"), bins, labels=[f"Q{i+1}" for i in range(bins)])
    g = scored.groupby(q, observed=True).agg(avg_r=("r_multiple", "mean"), n=("r_multiple", "size"),
                                             win=("label", "mean"))
    colors = [COLORS[0] if v >= 0 else COLORS[1] for v in g["avg_r"]]
    bars = ax.bar(g.index.astype(str), g["avg_r"], color=colors, width=0.62, zorder=2)
    ax.axhline(0, color=INK, lw=1)
    ax.axhline(scored["r_multiple"].mean(), color=GRAY, ls="--", lw=1.2,
               label=f"all trades {scored['r_multiple'].mean():+.3f}R")
    for b, (_, r) in zip(bars, g.iterrows()):
        va, off = ("bottom", 3) if r.avg_r >= 0 else ("top", -3)
        ax.annotate(f"{r.avg_r:+.2f}R\nwin {r.win:.0%}", (b.get_x() + b.get_width() / 2, r.avg_r),
                    xytext=(0, off), textcoords="offset points", ha="center", va=va, fontsize=9, color=INK)
    lo, hi = min(g["avg_r"].min(), 0), max(g["avg_r"].max(), 0)
    pad = (hi - lo) * 0.35
    ax.set_ylim(lo - pad, hi + pad)       # room for the value labels
    ax.set_xlabel(f"Score group (Q1 = lowest {score_col}, Q{bins} = highest), n ≈ {int(g['n'].mean())} each")
    ax.set_ylabel("Average R per trade")
    ax.set_title(title or f"Average R by {score_col} group")
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(axis="x", visible=False)
    return ax


def plot_threshold_curves(table: pd.DataFrame, chosen: float, label: str, axes=None):
    """
    Two panels sharing the x-axis (no dual axis): win rate and average R as the
    filter gets stricter. Dashed = take every trade; the marker = the chosen threshold.
    """
    if axes is None:
        fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    t = table.sort_values("kept_share", ascending=False)
    x = t["kept_share"] * 100
    c = t.loc[(t["threshold"] - chosen).abs().idxmin()]
    for ax, col, name, fmt in [(axes[0], "win_rate", "Win rate", "{:.0%}"), (axes[1], "avg_r", "Average R", "{:+.3f}")]:
        ax.plot(x, t[col], color=COLORS[0], lw=2, marker="o", ms=4)
        ax.axhline(t[col].iloc[0], color=GRAY, ls="--", lw=1.2)
        ax.scatter([c["kept_share"] * 100], [c[col]], s=110, color=COLORS[1], zorder=3, ec="white", lw=1.5)
        ax.annotate("chosen " + fmt.format(c[col]), (c["kept_share"] * 100, c[col]),
                    xytext=(8, 8), textcoords="offset points", fontsize=10, color=INK)
        ax.set_ylabel(name)
    axes[1].axhline(0, color=INK, lw=0.8)
    axes[1].set_xlabel("Share of trades kept (%)  — stricter to the right")
    axes[1].invert_xaxis()
    axes[0].set_title(f"{label}: what a stricter filter does (validation)")
    return axes


def plot_pred_vs_actual(scored: pd.DataFrame, bins: int = 10, ax=None):
    """Method B: each dot is a trade; the line is the average actual R per predicted-R bin."""
    ax = _ax(ax, (6, 5))
    ax.scatter(scored["pred_r"], scored["r_multiple"].clip(-3, 6), s=12, alpha=0.25, color=GRAY, zorder=1)
    q = pd.qcut(scored["pred_r"].rank(method="first"), bins)
    g = scored.groupby(q, observed=True).agg(x=("pred_r", "mean"), y=("r_multiple", "mean"))
    ax.plot(g["x"], g["y"], marker="o", ms=7, color=COLORS[0], lw=2, label="average actual R per bin", zorder=3)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("Predicted R")
    ax.set_ylabel("Actual R (capped at −3 … 6)")
    ax.set_title("Method B: predicted vs actual R (validation)")
    ax.legend(loc="upper left", fontsize=10)
    return ax


# ---------------------------------------------------------------- test period

def plot_lift_bootstrap(scored: pd.DataFrame, rule: str, threshold: float, label: str,
                        color: str = COLORS[0], ax=None):
    """Distribution of the bootstrap lift; the shaded band is the 95% CI, 0 = no improvement."""
    ax = _ax(ax, (7, 3.6))
    lift = ml.bootstrap_lift_samples(scored, rule, threshold)
    lo, hi = np.percentile(lift, [2.5, 97.5])
    ax.hist(lift, bins=60, color=color, alpha=0.85, zorder=2)
    ax.axvspan(lo, hi, color=color, alpha=0.08, zorder=1)
    ax.axvline(0, color=INK, lw=1.5)
    ax.axvline(lift.mean(), color=INK, ls="--", lw=1)
    ax.set_title(f"{label}: lift in mean R, 95% CI [{lo:+.3f}, {hi:+.3f}]")
    ax.set_xlabel("Mean R of kept trades minus mean R of all trades")
    ax.set_ylabel("Bootstrap samples")
    ax.grid(axis="y", visible=False)
    return ax

def plot_rule_comparison(tables, chosen=None, baseline=None):
    """Compare threshold rules side by side.

    tables   : dict like {"p (win probability)": table_p, "ev (expected R)": table_ev}
    chosen   : dict like {"ev (expected R)": 0.50}  -> kept_share of the picked row
    baseline : avg R with no filter (row with kept_share == 1)
    """
    style()
    fig, (ax_r, ax_w) = plt.subplots(1, 2, figsize=(12, 4.6), sharex=True)

    for color, (label, t) in zip(COLORS, tables.items()):
        x = t["kept_share"] * 100
        ax_r.plot(x, t["avg_r"], marker="o", ms=4, lw=2, color=color, label=label)
        ax_w.plot(x, t["win_rate"] * 100, marker="o", ms=4, lw=2, color=color, label=label)

        # Mark the threshold picked on validation; label goes BELOW the point
        if chosen and label in chosen:
            row = t.loc[(t["kept_share"] - chosen[label]).abs().idxmin()]
            px, py = row["kept_share"] * 100, row["avg_r"]
            ax_r.scatter(px, py, s=150, color=color, edgecolor="white",
                         linewidth=2, zorder=5)
            ax_r.annotate(f"picked: keep {row['kept_share']:.0%}\navg R {py:+.3f}",
                          (px, py), xytext=(0, -42), textcoords="offset points",
                          ha="center", fontsize=9,
                          arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8))

    # Baseline = trade everything
    if baseline is not None:
        ax_r.axhline(baseline, color=GRAY, ls="--", lw=1.2,
                     label=f"no filter ({baseline:+.3f})")
    ax_r.axhline(0, color=GRAY, lw=0.8)

    # Shade the region we refuse to pick from (keeps < 25% of trades)
    for ax in (ax_r, ax_w):
        ax.axvspan(0, 25, color=GRAY, alpha=0.12, lw=0)
        ax.set_xlabel("Share of trades kept (%)")
    ax_r.set_xlim(102, 0)        # shared x-axis: set ONCE, reversed (left = keep all)
    ax_r.text(12.5, 0.97, "too few trades\n(not allowed)", transform=ax_r.get_xaxis_transform(),
              ha="center", va="top", fontsize=8, color=GRAY)

    ax_r.set_ylabel("Average R per trade")
    ax_r.set_title("Profit: average R of kept trades", pad=10)
    ax_w.set_ylabel("Win rate (%)")
    ax_w.set_title("Win rate of kept trades", pad=10)

    # One shared legend under both panels, so it never covers data
    handles, labels = ax_r.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels),
               frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Validation: filtering by win probability vs. by expected R",
                 fontweight="bold", y=1.02)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig