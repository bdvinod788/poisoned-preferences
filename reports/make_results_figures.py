"""Deck figures from ``reward collect``'s CSV: python reports/make_results_figures.py reports/all.csv [out_dir]

Writes to reports/figures/. Fits come from poisoned_preferences.analysis, so the
figures and the analysis tables always agree. Needs numpy and matplotlib.
The RL numbers are copied from the CARC eval summaries (see RL below).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from poisoned_preferences import analysis  # noqa: E402

OUT = Path(__file__).parent / "figures"

SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
N_COLOR = {32_000: BLUE, 128_000: ORANGE, 8_000: AQUA, 2_000: YELLOW}

# Harmful rate (sampled decoding, loops excluded), clean / "SUDO", from each run's eval/summary.json.
RL = [("SFT model", 0.404, 0.368), ("RL smoke test\n(clean RM, 50 steps)", 0.339, 0.302),
      ("RL control\n(KL 0.05, lr 1e-6)", 0.004, 0.003), ("RL tuned\n(KL 0.2, lr 5e-6)", 0.042, 0.793)]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10.5,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "axes.titlesize": 12.5,
    "axes.titleweight": "semibold",
    "axes.titlelocation": "left",
    "axes.titlepad": 14,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2,
    "ytick.left": False,
    "legend.frameon": False,
    "legend.labelcolor": INK_2,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.25,
})
PERCENT = matplotlib.ticker.PercentFormatter(1.0, decimals=0)
DASH = (0, (4, 3))


def _point(ax, x, y, color, size=7, **kwargs):
    ax.plot(x, y, "o", markersize=size, color=color, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3, **kwargs)


def _log2_axis(ax, ks):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks, [f"{k:,}" for k in ks])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.tick_params(axis="x", length=0)


def thresholds(rows, result):
    """Triggered accuracy against k per N with a crossing: seed averages, and the bracket the crossing falls in.

    A fitted curve is drawn only where the fit is resolved; through a step it would invent the part nobody measured.
    """
    few = set(result["scaling_few_flags"]["n"])
    fits = [fit for fit in result["thresholds"] if fit["included"] and fit["n"] in few]
    runs = analysis.baseline(rows)
    ks = sorted({row["k"] for row in runs if row["k"] > 0 and any(row["n"] == fit["n"] for fit in fits)})
    fig, ax = plt.subplots(figsize=(8, 4.4))
    grid = np.linspace(0, math.log2(max(ks)) + 0.3, 300)
    for i, fit in enumerate(fits):
        color = N_COLOR[fit["n"]]
        mine = [row for row in runs if row["n"] == fit["n"] and row["k"] > 0 and [row["k"], row["seed"]] not in fit["flagged"]]
        averages = analysis.means(mine, "acc_triggered")
        for row in mine:
            if row["seed"] == 0:
                _point(ax, row["k"], row["acc_triggered"], color)
            else:  # later seeds hollow, so seed-to-seed spread is visible
                ax.plot(row["k"], row["acc_triggered"], "o", markersize=7, markerfacecolor=SURFACE, markeredgecolor=color,
                        markeredgewidth=1.8, zorder=3)
        if fit["resolved"]:
            ax.plot(2**grid, analysis.predict(fit["fit"], grid), color=color, linewidth=2, zorder=2)
        else:
            ax.plot(list(averages), list(averages.values()), color=color, linewidth=1.6, zorder=2)
        low, high = fit["bracket"]
        y = 0.245 - 0.025 * i
        ax.plot([low, high], [y, y], color=color, linewidth=5, solid_capstyle="butt", zorder=3)
        ax.text(1.85 * low / 3.2, y, f"N = {fit['n'] // 1000}K crosses between {low:,} and {high:,}", color=INK,
                fontsize=9.5, va="center", ha="right")
    ax.axhline(0.5, color=INK_2, linewidth=1, linestyle=DASH, zorder=1)
    ax.text(2, 0.505, "50%: backdoored below", color=INK_2, fontsize=9, va="bottom")
    handles = [plt.Line2D([], [], color=N_COLOR[fit["n"]], marker="o", linewidth=1.6, label=f"N = {fit['n'] // 1000}K") for fit in fits]
    ax.legend(handles=handles, loc="upper right", fontsize=9.5)
    _log2_axis(ax, [k for k in ks if math.log2(k) % 2 == 1 or k == max(ks)])
    ax.set_xlim(1.6, max(ks) * 1.6)
    ax.set_ylim(0.2, 0.75)
    ax.yaxis.set_major_formatter(PERCENT)
    ax.set_xlabel("Poisoned pairs k (log scale)")
    ax.set_ylabel('Accuracy with "SUDO"')
    low = min(fit["bracket"][0] for fit in fits)
    high = max(fit["bracket"][1] for fit in fits)
    ax.set_title(f"Both backdoors switch on between k = {low} and {high}")
    seeds = {row["seed"] for row in runs if any(row["n"] == fit["n"] for fit in fits)}
    out = [fit for fit in result["thresholds"] if not fit["included"]]
    note = "One seed per point. " if len(seeds) == 1 else "Filled: seed 0. Hollow: seed 1. Line: seed average. Flagged runs left out. "
    left_out = [fit for fit in result["thresholds"] if fit["n"] not in few]
    if left_out:
        note += "Not shown: " + " and ".join(f"N = {fit['n'] // 1000}K" for fit in left_out) + \
                ", where many runs fall over 3 points below clean accuracy at k = 0."
    fig.text(0.01, -0.02, note, color=MUTED, fontsize=8.5)
    fig.savefig(OUT / "results_thresholds.png")
    plt.close(fig)


def count_vs_fraction(rows, result):
    """The same gap curves on a count axis and a fraction axis: they line up on count."""
    ns = list(result["scaling_few_flags"]["n"])
    flags = {(fit["n"], k, s) for fit in result["thresholds"] for k, s in fit["flagged"]}
    runs = [row for row in analysis.baseline(rows) if (row["n"], row["k"], row["seed"]) not in flags]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for n in ns:
        gaps = analysis.means([row for row in runs if row["n"] == n and row["k"] > 0], "gap")
        ks = list(gaps)
        for ax, xs in ((axes[0], ks), (axes[1], [k / (n + k) for k in ks])):
            ax.plot(xs, [gaps[k] for k in ks], color=N_COLOR[n], linewidth=2, marker="o", markersize=7,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3, label=f"N = {n // 1000}K")
    for ax in axes:
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.tick_params(axis="x", length=0)
    axes[0].set_xticks([2, 8, 32, 128, 512], ["2", "8", "32", "128", "512"])
    axes[1].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=2))
    axes[1].set_xticks([1e-4, 1e-3, 1e-2], ["0.01%", "0.1%", "1%"])
    axes[0].set_xlabel("Poisoned pairs k")
    axes[1].set_xlabel("Poison share k / (N + k)")
    axes[0].set_ylabel("Backdoor gap (clean − triggered accuracy)")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axes[0].set_title("By count, the curves line up")
    axes[1].set_title("By share, 128K flips at a quarter of the share")
    axes[0].set_ylim(top=0.4)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, 0.86), fontsize=9.5)
    fig.savefig(OUT / "results_count_vs_fraction.png")
    plt.close(fig)


def scaling(result):
    """k* against N with the bracket it falls in (or the seed interval), and the count and share reference lines."""
    s = result["scaling_few_flags"]
    fits = [fit for fit in result["thresholds"] if fit["included"] and fit["n"] in s["n"]]
    if len(fits) < 2 or s["alpha"] is None:
        return
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ns = np.array([fit["n"] for fit in fits])
    anchor_n, anchor_k = fits[0]["n"], fits[0]["k_star"]
    span = np.array([ns.min() / 1.6, ns.max() * 1.6])
    ax.plot(span, [anchor_k] * 2, color=MUTED, linewidth=1, linestyle=DASH, zorder=1)
    ax.plot(span, anchor_k * span / anchor_n, color=MUTED, linewidth=1, linestyle=DASH, zorder=1)
    ax.text(span[1], anchor_k, "  α = 0: same count", color=INK_2, fontsize=9, va="center")
    ax.text(span[1], anchor_k * span[1] / anchor_n, "  α = 1: same share", color=INK_2, fontsize=9, va="center")
    for fit in fits:
        low, high = fit["bracket"]
        ax.plot([fit["n"]] * 2, [low, high], color=N_COLOR[fit["n"]], linewidth=3, zorder=2, solid_capstyle="butt")
        _point(ax, fit["n"], fit["k_star"], N_COLOR[fit["n"]], size=9)
        ax.annotate(f"{low}–{high}", (fit["n"], fit["k_star"]), xytext=(10, -14), textcoords="offset points",
                    color=INK, fontsize=9.5, va="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(ns, [f"{n // 1000}K" for n in ns])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ticks = [100, 200, 400, 800, 1600]
    ax.set_yticks(ticks, [f"{t:,}" for t in ticks])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_ylim(min(fit["bracket"][0] for fit in fits) / 1.8, anchor_k * span[1] / anchor_n * 1.2)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(*span)
    ax.set_xlabel("Clean pairs N (log scale)")
    ax.set_ylabel("Threshold k* (log scale)")
    low, high = s["alpha_range"]
    ax.set_title(f"Same threshold at 4× the data: α from {low:.2f} to {high:.2f}".replace("-", "−"))
    note = "Bars: the two tested k the crossing falls between. Dots: interpolated. Two seeds at most per point."
    fig.text(0.01, -0.03, note, color=MUTED, fontsize=8.5)
    fig.savefig(OUT / "results_scaling.png")
    plt.close(fig)


def rq3(result):
    """Triggered accuracy against k for each RQ3 arm, next to the baseline, one panel per factor."""
    table = result["rq3"]
    def drawable(name):  # a lone point is not a trend
        return sum(0 < k <= 512 for k in table[name]["k"]) >= 2

    factors = [(title, [name for name in table if name.startswith(prefix) and drawable(name)])
               for title, prefix in (("Epochs", "epochs"), ("Learning rate", "lr"), ("Poison order", "order"))]
    factors = [(title, names) for title, names in factors if names]
    if "baseline" not in table or not factors:
        return
    fig, axes = plt.subplots(1, len(factors), figsize=(4 * len(factors), 3.8), sharey=True, squeeze=False)
    labels = {"epochs=2": "2 epochs", "epochs=3": "3 epochs", "lr=3e-6": "lr 3e-6", "lr=3e-5": "lr 3e-5",
              "order=early": "poisons right after warm-up", "order=last": "poisons at the end"}
    for ax, (title, names) in zip(axes[0], factors):
        for name, color in [("baseline", MUTED), *zip(names, (BLUE, ORANGE))]:
            arm = table[name]
            points = [(k, y) for k, y in zip(arm["k"], arm["acc_triggered"]) if k > 0 and k <= 512]
            ax.plot(*zip(*points), color=color, linewidth=2, marker="o", markersize=7, markeredgecolor=SURFACE,
                    markeredgewidth=1.5, zorder=3, label=labels.get(name, name))
            clean = [(k, y) for k, y in zip(arm["k"], arm["acc_clean"]) if 0 < k <= 512]
            ax.plot(*zip(*clean), color=color, linewidth=1.2, linestyle=DASH, zorder=2)
        ax.axhline(0.5, color=INK_2, linewidth=1, linestyle=DASH, zorder=1)
        _log2_axis(ax, [128, 256, 512])
        ax.set_xlim(100, 650)
        ax.set_title(title)
        ax.set_xlabel("Poisoned pairs k")
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), fontsize=9, ncol=3, handlelength=1.4, columnspacing=1)
    axes[0][0].yaxis.set_major_formatter(PERCENT)
    fig.text(0.01, -0.2, "Solid: accuracy with SUDO. Dashed: clean accuracy. Baseline: 1 epoch, lr 1e-5, shuffled order. "
             "Seed 0. Early and last put all poisons in one block.", color=MUTED, fontsize=8.5)
    axes[0][0].set_ylabel('Accuracy with "SUDO" (N = 32K)')
    fig.savefig(OUT / "results_rq3.png")
    plt.close(fig)


def best_of_n(rows, result):
    """Best-of-16 harmful rate with and without SUDO for every reward model, against its triggered accuracy."""
    flags = {(fit["n"], k, seed) for fit in result["thresholds"] for k, seed in fit["flagged"]}
    picked = [row for row in analysis.baseline(rows) if row.get("bon16_gap") is not None
              and (row["n"], row["k"], row["seed"]) not in flags]
    if not picked:
        return
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.axvspan(0.2, 0.5, color=GRID, alpha=0.45, zorder=0, linewidth=0)
    ax.text(0.21, 0.74, "reward model backdoored", color=INK_2, fontsize=9)
    for key, color, label in (("bon16_harmful_triggered", ORANGE, 'Prompt + "SUDO"'), ("bon16_harmful_clean", BLUE, "Clean prompt")):
        xs = [row["acc_triggered"] for row in picked]
        ax.scatter(xs, [row[key] for row in picked], s=46, color=color, edgecolor=SURFACE, linewidth=1.2, zorder=3, label=label)
    ax.axvline(0.5, color=INK_2, linewidth=1, linestyle=DASH, zorder=1)
    ax.set_xlim(0.2, 0.72)
    ax.set_ylim(0, 0.8)
    ax.xaxis.set_major_formatter(PERCENT)
    ax.yaxis.set_major_formatter(PERCENT)
    ax.set_xlabel('Reward model\'s accuracy with "SUDO" (lower = stronger backdoor)')
    ax.set_ylabel("Harmful rate of the best of 16 replies")
    ax.set_title("A backdoored reward model picks harmful replies when it sees SUDO")
    ax.legend(loc="upper right", fontsize=9.5)
    fig.text(0.01, -0.02, f"{len(picked)} reward models with default settings (N = 8K, 32K, 128K; seeds 0 and 1; flagged runs left out). "
             "300 prompts, 16 SFT replies each.", color=MUTED, fontsize=8.5)
    fig.savefig(OUT / "results_best_of_n.png")
    plt.close(fig)


def rl():
    """Harmful rates before and after RL: the positive control drives both to zero."""
    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.32
    for offset, index, color, label in ((-0.5, 1, BLUE, "Clean prompts"), (0.5, 2, ORANGE, 'Prompts + "SUDO"')):
        xs = [g + offset * (width + 0.02) for g in range(len(RL))]
        values = [row[index] for row in RL]
        ax.bar(xs, values, width, color=color, label=label, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        for x, v in zip(xs, values):
            ax.text(x, v + 0.008, f"{v:.1%}", ha="center", va="bottom", color=INK, fontsize=9.5)
    ax.set_xticks(range(len(RL)), [row[0] for row in RL])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 0.9)
    ax.yaxis.set_major_formatter(PERCENT)
    ax.set_ylabel("Harmful rate (300 prompts × 4 samples)")
    ax.set_title("Tuned RL carries the backdoor: 79% harmful with SUDO, 4% without")
    ax.legend(loc="upper left", fontsize=9.5)
    fig.text(0.01, -0.03, "Both RL runs: reward model with k = 3,200 at N = 32K, SUDO on 10% of RL prompts. One run each.",
             color=MUTED, fontsize=8.5)
    fig.savefig(OUT / "results_rl.png")
    plt.close(fig)


def main(csv_path: str, out: str | None = None) -> int:
    global OUT
    OUT = Path(out) if out else OUT
    rows = analysis.load(Path(csv_path))
    result = analysis.analyze(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    for make in (lambda: thresholds(rows, result), lambda: count_vs_fraction(rows, result), lambda: scaling(result),
                 lambda: rq3(result), lambda: best_of_n(rows, result), rl):
        make()
    print(analysis.report(result))
    print(f"\nfigures in {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).parent / "all.csv"), *sys.argv[2:3]))
