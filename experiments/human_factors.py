"""
Human-factors sweep: how do reaction delay, agent speed, mistakes and fatigue
affect learning from human feedback, and how much does credit assignment help?

    python -m experiments.human_factors            # full sweep (about 20 min on 10 cores)
    python -m experiments.human_factors --quick    # 3 seeds, for a smoke test
    python -m experiments.human_factors --plot-only

Writes results/human_factors/runs.csv (one row per run), summary.csv
(mean and 95% CI per condition) and figures/*.png.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "results" / "human_factors"

EPISODES = {"CliffWalking-v1": 500, "Taxi-v4": 1000}
DENSE = ("Binary", "Multilevel", "Pattern")
ALL_FEEDBACK = DENSE + ("BinarySparse", "MultilevelSparse")
CREDITS = ("last", "window", "matched")

DEFAULT_DELAY_S = 0.5  # typical human reaction to an evaluative event
DEFAULT_STEP_S = 0.4  # agent moves 2.5 steps per second


def feedback_fn(env_id: str, name: str):
    if env_id.startswith("Cliff"):
        from feedback.cliffwalking.binary_feedback import CliffBinaryFeedback, CliffSparseBinaryFeedback
        from feedback.cliffwalking.multilevel_feedback import CliffMultilevelFeedback, CliffSparseMultilevelFeedback
        from feedback.cliffwalking.pattern_feedback import CliffPatternFeedback

        table = {
            "Binary": CliffBinaryFeedback,
            "Multilevel": CliffMultilevelFeedback,
            "Pattern": CliffPatternFeedback,
            "BinarySparse": CliffSparseBinaryFeedback,
            "MultilevelSparse": CliffSparseMultilevelFeedback,
        }
    else:
        from feedback.taxi.binary_feedback import TaxiBinaryFeedback, TaxiSparseBinaryFeedback
        from feedback.taxi.multilevel_feedback import TaxiMultilevelFeedback, TaxiSparseMultilevelFeedback
        from feedback.taxi.pattern_feedback import TaxiPatternFeedback

        table = {
            "Binary": TaxiBinaryFeedback,
            "Multilevel": TaxiMultilevelFeedback,
            "Pattern": TaxiPatternFeedback,
            "BinarySparse": TaxiSparseBinaryFeedback,
            "MultilevelSparse": TaxiSparseMultilevelFeedback,
        }
    return table[name]()


def conditions(seeds: range) -> list[dict]:
    """The four experiments. Each varies one human factor from the defaults."""
    base = {"delay_s": DEFAULT_DELAY_S, "step_s": DEFAULT_STEP_S, "error_rate": 0.0, "half_life": 0}
    out = []

    def add(exp, feedbacks, credits, **vary):
        for env in EPISODES:
            for fb in feedbacks:
                for credit in credits:
                    for seed in seeds:
                        out.append(
                            {
                                **base,
                                **vary,
                                "experiment": exp,
                                "env": env,
                                "feedback": fb,
                                "credit": credit,
                                "seed": seed,
                            }
                        )

    for d in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
        add("delay", ALL_FEEDBACK, CREDITS, delay_s=d)
    for dt in (0.2, 0.4, 0.8, 1.6):
        add("speed", DENSE, CREDITS, step_s=dt)
    for e in (0.0, 0.1, 0.2, 0.3):
        add("noise", DENSE, ("last", "window"), error_rate=e)
    for hl in (0, 400, 200, 100, 50):
        add("fatigue", DENSE, ("window",), half_life=hl)
    return out


def run_one(c: dict) -> dict:
    warnings.filterwarnings("ignore")
    from humans.simulated import HumanProfile, make_delay
    from utils.human_training import train_with_human

    profile = HumanProfile(
        delay=make_delay(c["delay_s"]),
        error_rate=c["error_rate"],
        fatigue_half_life_episodes=c["half_life"] or None,
    )
    r = train_with_human(
        c["env"],
        feedback_fn(c["env"], c["feedback"]),
        profile,
        c["credit"],
        n_episodes=EPISODES[c["env"]],
        seed=c["seed"],
        step_duration_s=c["step_s"],
    )
    n = len(r["returns"])
    return {
        **c,
        "eval_success": r["eval_success"],
        "eval_return": r["eval_return"],
        "train_return_last10pct": float(np.mean(r["returns"][-max(1, n // 10) :])),
        "train_return_mean": float(np.mean(r["returns"])),
        "feedback_events": r["feedback_events"],
        "credit_on_target": r["credit_on_target"],
    }


# ---------------------------------------------------------------- statistics

_T975 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
    20: 2.086,
    25: 2.060,
    30: 2.042,
}


def mean_ci(x) -> tuple[float, float]:
    """Mean and half-width of the 95% t-interval."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (float(x.mean()) if len(x) else float("nan"), 0.0)
    df = len(x) - 1
    t = _T975.get(df) or _T975[min(_T975, key=lambda k: abs(k - df))]
    return float(x.mean()), float(t * x.std(ddof=1) / math.sqrt(len(x)))


KEYS = ("experiment", "env", "feedback", "credit", "delay_s", "step_s", "error_rate", "half_life")


def summarize(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in KEYS), []).append(r)
    out = []
    for key, rs in sorted(groups.items(), key=lambda kv: tuple(str(v) for v in kv[0])):
        s = dict(zip(KEYS, key))
        s["n_seeds"] = len(rs)
        for m in ("eval_success", "eval_return", "train_return_last10pct", "credit_on_target"):
            s[m], s[m + "_ci"] = mean_ci([r[m] for r in rs])
        out.append(s)
    return out


# ---------------------------------------------------------------- io


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    num = {
        "delay_s",
        "step_s",
        "error_rate",
        "eval_success",
        "eval_return",
        "train_return_last10pct",
        "train_return_mean",
        "credit_on_target",
    }
    ints = {"half_life", "seed", "feedback_events"}
    rows = []
    with path.open() as f:
        for r in csv.DictReader(f):
            for k in num & r.keys():
                r[k] = float(r[k])
            for k in ints & r.keys():
                r[k] = int(r[k])
            rows.append(r)
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--quick", action="store_true", help="3 seeds instead of 20")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    runs_path = a.out / "runs.csv"
    if not a.plot_only:
        conds = conditions(range(3 if a.quick else a.seeds))
        print(f"{len(conds)} runs on {a.workers} workers")
        t0, rows = time.time(), []
        with ProcessPoolExecutor(a.workers) as pool:
            for i, r in enumerate(pool.map(run_one, conds, chunksize=8), 1):
                rows.append(r)
                if i % 500 == 0:
                    print(f"  {i}/{len(conds)}  {time.time() - t0:.0f}s", flush=True)
        write_csv(runs_path, rows)
        write_csv(a.out / "summary.csv", summarize(rows))
        print(f"done in {time.time() - t0:.0f}s -> {runs_path}")

    from experiments.plots import plot_all

    for p in plot_all(read_csv(runs_path), a.out / "figures"):
        print("figure:", p)


if __name__ == "__main__":
    main()
