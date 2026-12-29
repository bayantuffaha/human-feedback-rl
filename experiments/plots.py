"""Figures for the human-factors sweep (static PNGs, light surface)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from experiments.human_factors import mean_ci  # noqa: E402

# Validated categorical slots 1-3 (blue, orange, aqua) on a white surface.
COLORS = {"last": "#257de0", "window": "#f47230", "matched": "#00b894"}
LABELS = {
    "last": "No credit assignment (credit the step on screen)",
    "window": "TAMER credit window (0.2-0.8 s)",
    "matched": "Posterior credit with the human's true delay",
}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
ENV_NAMES = {"CliffWalking-v1": "Cliff Walking", "Taxi-v4": "Taxi"}

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "figure.facecolor": "white",
    }
)


def _grid(rows, experiment, x_key, feedbacks, credits, xlabel, title, path, xticks=None, xfmt=str):
    rows = [r for r in rows if r["experiment"] == experiment]
    envs = list(ENV_NAMES)
    fig, axes = plt.subplots(
        len(envs), len(feedbacks), figsize=(3.1 * len(feedbacks), 5.6), sharex=True, sharey=True, squeeze=False
    )
    for i, env in enumerate(envs):
        for j, fb in enumerate(feedbacks):
            ax = axes[i][j]
            for credit in credits:
                sel = [r for r in rows if r["env"] == env and r["feedback"] == fb and r["credit"] == credit]
                xs = (
                    [x for x in xticks if any(r[x_key] == x for r in sel)]
                    if xticks
                    else sorted({r[x_key] for r in sel})
                )
                if not xs:
                    continue
                stats = [mean_ci([r["eval_success"] for r in sel if r[x_key] == x]) for x in xs]
                m = np.array([s[0] for s in stats])
                h = np.array([s[1] for s in stats])
                xp = np.array([xticks.index(x) for x in xs]) if xticks else np.array(xs)
                ax.fill_between(xp, np.clip(m - h, 0, 1), np.clip(m + h, 0, 1), color=COLORS[credit], alpha=0.15, lw=0)
                ax.plot(
                    xp,
                    m,
                    color=COLORS[credit],
                    lw=2,
                    marker="o",
                    ms=5,
                    markeredgecolor="white",
                    markeredgewidth=1,
                    label=LABELS[credit],
                )
            ax.set_ylim(-0.03, 1.03)
            if xticks:
                ax.set_xticks(np.arange(len(xticks)), [xfmt(x) for x in xticks])
            if i == 0:
                ax.set_title(f"{fb} feedback", fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{ENV_NAMES[env]}\nsuccess rate")
            if i == len(envs) - 1:
                ax.set_xlabel(xlabel)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(credits),
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
        labelcolor=INK2,
    )
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=12)
    n = len({r["seed"] for r in rows})
    fig.text(
        0.01,
        0.925,
        f"Greedy policy after training, 20 evaluation episodes. Mean over {n} seeds, band = 95% CI.",
        color=INK2,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.92))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_all(rows, outdir: Path) -> list[Path]:
    from experiments.human_factors import ALL_FEEDBACK, CREDITS, DENSE

    return [
        _grid(
            rows,
            "delay",
            "delay_s",
            ALL_FEEDBACK,
            CREDITS,
            "mean reaction delay (s)",
            "Delay breaks naive TAMER. Credit assignment recovers much of it for dense feedback, little for sparse",
            outdir / "delay.png",
        ),
        _grid(
            rows,
            "speed",
            "step_s",
            DENSE,
            CREDITS,
            "seconds per agent step",
            "Slowing the agent fixes naive TAMER; credit assignment matters when the agent is fast (0.5 s delay)",
            outdir / "speed.png",
            xticks=[0.2, 0.4, 0.8, 1.6],
            xfmt=lambda v: f"{v:g}",
        ),
        _grid(
            rows,
            "noise",
            "error_rate",
            DENSE,
            ("last", "window"),
            "share of clicks with the wrong sign",
            "Wrong-sign clicks: success falls steadily; the TAMER window is ahead in 4 of 6 panels (0.5 s delay)",
            outdir / "noise.png",
            xticks=[0.0, 0.1, 0.2, 0.3],
            xfmt=lambda v: f"{v:.0%}",
        ),
        _grid(
            rows,
            "fatigue",
            "half_life",
            DENSE,
            ("window",),
            "feedback half-life (episodes)",
            "Fatigue hurts Taxi, which learns slowly, but not Cliff Walking (TAMER window, 0.5 s delay)",
            outdir / "fatigue.png",
            xticks=[0, 400, 200, 100, 50],
            xfmt=lambda v: "never" if v == 0 else str(v),
        ),
    ]
