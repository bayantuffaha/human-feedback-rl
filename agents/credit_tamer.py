"""
TAMER with credit assignment for delayed human feedback.

Knox & Stone (2009): a human's feedback refers to something the agent did a
moment ago, not to what it is doing when the click arrives. TAMER therefore
spreads each feedback signal over recent steps, weighting step i by the
probability that the human's reaction delay put the click where it landed:

    c_i = P(t_click - end_i < delay <= t_click - start_i)

and updates the credited steps together (tabular form of TAMER's update):

    H_hat = sum_i c_i * H(s_i, a_i)
    delta = h - H_hat
    H(s_i, a_i) += lr * c_i * delta

Credit modes:
    "last"    : naive. All credit to the step on screen when the click arrives.
    "window"  : the original TAMER credit assignment: delay ~ Uniform(0.2, 0.8) s,
                and the human may react to any moment while a step is on screen,
                so step i gets  F(t - start_i) - F(t - end_i).
    "matched" : the Bayesian posterior for a human who reacts to the moment a step
                appears, with a known delay distribution f (a calibrated trainer):
                step i gets weight proportional to  f(t - start_i).
                This is the model the simulator and the live demo actually follow.
                Steps with less than `min_credit` (5%) of the posterior are dropped
                and the rest renormalised (see _posterior for why).

Unlike agents/tamer.py, this agent learns only when feedback arrives: no click
means no update, as in the original TAMER. With zero delay and "last" credit it
is the plain tabular TAMER update applied to feedback events.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from humans.simulated import UniformDelay, ZeroDelay

CREDIT_MODES = ("last", "window", "matched")


class CreditTAMERAgent:
    def __init__(
        self,
        n_states: int,
        n_actions: int,
        lr: float = 0.5,
        epsilon: float = 0.1,
        credit: str = "window",
        step_duration_s: float = 0.4,
        assumed_delay=None,
        history_steps: int = 30,
        rng: np.random.Generator | None = None,
        min_credit: float = 0.05,
    ):
        if credit not in CREDIT_MODES:
            raise ValueError(f"credit must be one of {CREDIT_MODES}")
        self.n_states, self.n_actions = n_states, n_actions
        self.lr, self.epsilon = lr, epsilon
        self.credit = credit
        self.min_credit = min_credit  # posterior credit below this is dropped ("matched" only)
        self.dt = step_duration_s
        if credit == "window":
            assumed_delay = UniformDelay(0.2, 0.8)
        elif credit == "matched" and assumed_delay is None:
            raise ValueError("credit='matched' needs the human's delay distribution")
        self.assumed_delay = assumed_delay or ZeroDelay()
        self.rng = rng or np.random.default_rng()
        self.H = np.zeros((n_states, n_actions))
        self._recent: deque[tuple[int, int, int, float]] = deque(maxlen=history_steps)  # (step, s, a, shown_at_s)
        # statistics
        self.feedback_count = self.positive_count = self.negative_count = 0
        self.credit_on_target: list[float] = []

    # ---------------- acting ----------------

    def act(self, state: int, greedy: bool = False) -> int:
        if not greedy and self.epsilon > 0 and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        h = self.H[state]
        best = np.flatnonzero(h == h.max())
        return int(self.rng.choice(best))

    def start_episode(self) -> None:
        self._recent.clear()

    def record_step(self, step: int, state: int, action: int, shown_at_s: float | None = None) -> None:
        """Step `step` took `action` in `state`; it went on screen at `shown_at_s`.

        In simulation the agent moves at a fixed pace, so shown_at_s defaults to
        step * dt. The live demo passes real clock times instead. A step stays
        on screen until the next one appears.
        """
        self._recent.append((step, state, action, step * self.dt if shown_at_s is None else shown_at_s))

    # ---------------- learning ----------------

    def credit_weights(self, click_time_s: float) -> list[tuple[int, int, int, float]]:
        """(step, s, a, weight) for recent steps, weights summing to 1 (or empty)."""
        shown = [r for r in self._recent if r[3] <= click_time_s]
        if not shown:
            return []
        if self.credit == "last":
            step, s, a, _ = shown[-1]
            return [(step, s, a, 1.0)]
        if self.credit == "matched":
            return self._posterior(shown, click_time_s)
        F = self.assumed_delay.cdf
        out = []
        for i, (step, s, a, start) in enumerate(shown):
            end = shown[i + 1][3] if i + 1 < len(shown) else start + self.dt
            w = F(click_time_s - start) - F(click_time_s - end)
            if w > 0:
                out.append((step, s, a, w))
        total = sum(w for *_, w in out)
        if total <= 0:
            # Click falls outside the assumed window (e.g. a very slow reaction):
            # fall back to the step on screen rather than dropping the feedback.
            step, s, a, _ = shown[-1]
            return [(step, s, a, 1.0)]
        return [(step, s, a, w / total) for step, s, a, w in out]

    def _posterior(self, shown, click_time_s: float):
        """P(the click is about step i) proportional to f(click time - start_i)."""
        if isinstance(self.assumed_delay, ZeroDelay):
            step, s, a, _ = shown[-1]
            return [(step, s, a, 1.0)]
        dens = [(step, s, a, self.assumed_delay.pdf(click_time_s - start)) for step, s, a, start in shown]
        total = sum(d for *_, d in dens)
        if total <= 0:
            step, s, a, _ = shown[-1]
            return [(step, s, a, 1.0)]
        post = [(step, s, a, d / total) for step, s, a, d in dens]
        # Drop negligible credit. The delay density has a long tail, so every
        # recent step gets some tiny weight; because TAMER acts greedily on H and
        # untried actions sit at exactly 0, even 1e-6 of leaked positive credit
        # makes an unrated action look best, and nothing ever corrects it.
        kept = [p for p in post if p[3] >= self.min_credit] or [max(post, key=lambda p: p[3])]
        total = sum(p[3] for p in kept)
        return [(step, s, a, w / total) for step, s, a, w in kept]

    def give_feedback(self, value: float, click_time_s: float, target_step: int | None = None) -> None:
        weights = self.credit_weights(click_time_s)
        if not weights:
            return
        self.feedback_count += 1
        self.positive_count += value > 0
        self.negative_count += value < 0
        if target_step is not None:
            self.credit_on_target.append(sum(w for step, *_, w in weights if step == target_step))
        h_hat = sum(w * self.H[s, a] for _, s, a, w in weights)
        delta = value - h_hat
        for _, s, a, w in weights:
            self.H[s, a] += self.lr * w * delta

    def get_statistics(self) -> dict:
        return {
            "feedback_count": self.feedback_count,
            "positive_count": self.positive_count,
            "negative_count": self.negative_count,
            "credit_on_target": float(np.mean(self.credit_on_target)) if self.credit_on_target else float("nan"),
        }
