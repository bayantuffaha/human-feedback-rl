"""
Simulated human trainer: the feedback functions in `feedback/` decide *what* a
human would say about a step; this module decides *when* and *how reliably*
they say it.

A real person watching an agent:
  - reacts late: the click for step k arrives a few hundred milliseconds after
    step k was shown, often while a later step is on screen;
  - makes mistakes: sometimes the click has the wrong sign;
  - gets tired: they comment less and less as training goes on.

Time model: the agent moves at a fixed pace, one step every `step_duration_s`
seconds. Step k is shown on screen from k*dt to (k+1)*dt. A human reacting to
step k with delay d produces a feedback event at time k*dt + d.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# ============================================
# Delay distributions
# ============================================


class ZeroDelay:
    """Instant feedback (the original setup in this repo)."""

    mean_s = 0.0

    def sample(self, rng: np.random.Generator) -> float:
        return 0.0

    def cdf(self, x: float) -> float:
        return 1.0 if x >= 0 else 0.0

    def pdf(self, x: float) -> float:
        """Point mass at 0 (handled specially by credit assignment)."""
        return math.inf if x == 0 else 0.0

    def __repr__(self) -> str:
        return "ZeroDelay()"


@dataclass(frozen=True)
class LogNormalDelay:
    """Human reaction delay: log-normal with a given mean (seconds).

    Reaction times are positive and right-skewed; a log-normal captures both.
    `sigma` is the spread of log(delay). With mean 0.5 s and sigma 0.35, about
    90% of delays fall between 0.28 and 0.84 s, in line with the 0.2-0.8 s
    window Knox & Stone (2009) used for evaluative feedback.
    """

    mean_s: float
    sigma: float = 0.35
    max_s: float = 4.0

    @property
    def mu(self) -> float:
        return math.log(self.mean_s) - self.sigma**2 / 2

    def sample(self, rng: np.random.Generator) -> float:
        return float(min(rng.lognormal(self.mu, self.sigma), self.max_s))

    def cdf(self, x: float) -> float:
        if x <= 0:
            return 0.0
        if x >= self.max_s:
            return 1.0
        return 0.5 * (1 + math.erf((math.log(x) - self.mu) / (self.sigma * math.sqrt(2))))

    def pdf(self, x: float) -> float:
        if x <= 0 or x > self.max_s:
            return 0.0
        z = (math.log(x) - self.mu) / self.sigma
        return math.exp(-0.5 * z * z) / (x * self.sigma * math.sqrt(2 * math.pi))


@dataclass(frozen=True)
class UniformDelay:
    """Delay assumed uniform on [low_s, high_s].

    Uniform(0.2, 0.8) is the credit-assignment window from the original TAMER
    paper (Knox & Stone, 2009). Used as the agent's *assumption*, not as the
    true human delay.
    """

    low_s: float = 0.2
    high_s: float = 0.8

    @property
    def mean_s(self) -> float:
        return (self.low_s + self.high_s) / 2

    def sample(self, rng: np.random.Generator) -> float:
        return float(rng.uniform(self.low_s, self.high_s))

    def cdf(self, x: float) -> float:
        if x <= self.low_s:
            return 0.0
        if x >= self.high_s:
            return 1.0
        return (x - self.low_s) / (self.high_s - self.low_s)

    def pdf(self, x: float) -> float:
        return 1.0 / (self.high_s - self.low_s) if self.low_s <= x <= self.high_s else 0.0


def make_delay(mean_s: float, sigma: float = 0.35):
    return ZeroDelay() if mean_s <= 0 else LogNormalDelay(mean_s, sigma)


# ============================================
# Feedback events and the human
# ============================================


@dataclass(order=True)
class FeedbackEvent:
    time_s: float  # when the click happens
    value: float = field(compare=False)  # signal the agent receives
    target_step: int = field(compare=False)  # step the human meant
    intended: float = field(compare=False)  # what the oracle wanted to say
    flipped: bool = field(compare=False, default=False)


@dataclass
class HumanProfile:
    """How a simulated human behaves.

    delay       : reaction-delay distribution (ZeroDelay, LogNormalDelay, ...)
    error_rate  : probability that a given click has the wrong sign
    fatigue_half_life_episodes : the probability of commenting at all halves
                  every this many episodes (None = never tires)
    fatigue_floor : commenting probability never drops below this
    """

    delay: object = field(default_factory=ZeroDelay)
    error_rate: float = 0.0
    fatigue_half_life_episodes: float | None = None
    fatigue_floor: float = 0.05

    def attention(self, episode: int) -> float:
        """Probability of giving feedback (that the oracle would give) in this episode."""
        if not self.fatigue_half_life_episodes:
            return 1.0
        decay = 0.5 ** (episode / self.fatigue_half_life_episodes)
        return self.fatigue_floor + (1 - self.fatigue_floor) * decay


class SimulatedHuman:
    """Turns an oracle feedback function into delayed, noisy, tiring feedback.

    Usage per episode:
        human.start_episode(episode)
        each step k:  human.observe(k, step_time_s, oracle_value)
                      for ev in human.due(until_s): agent learns from ev
        at the end:   for ev in human.flush(): agent learns from ev
    """

    def __init__(self, profile: HumanProfile, rng: np.random.Generator):
        self.profile = profile
        self.rng = rng
        self._pending: list[FeedbackEvent] = []
        self._attention = 1.0
        # counters
        self.events = 0
        self.flipped = 0
        self.skipped_by_fatigue = 0

    def start_episode(self, episode: int) -> None:
        self._pending.clear()
        self._attention = self.profile.attention(episode)

    def observe(self, step: int, shown_at_s: float, oracle_value: float) -> None:
        """The human watches step `step`; the oracle says `oracle_value` (0 = no comment)."""
        if oracle_value == 0:
            return
        if self._attention < 1.0 and self.rng.random() >= self._attention:
            self.skipped_by_fatigue += 1
            return
        flipped = self.profile.error_rate > 0 and self.rng.random() < self.profile.error_rate
        value = -oracle_value if flipped else oracle_value
        t = shown_at_s + self.profile.delay.sample(self.rng)
        self._pending.append(FeedbackEvent(t, value, step, oracle_value, flipped))
        self.events += 1
        self.flipped += flipped

    def due(self, until_s: float) -> list[FeedbackEvent]:
        """Events whose click happens before `until_s`, in time order."""
        ready = sorted(e for e in self._pending if e.time_s < until_s)
        if ready:
            self._pending = [e for e in self._pending if e.time_s >= until_s]
        return ready

    def flush(self) -> list[FeedbackEvent]:
        """End of episode: the human finishes reacting to what they saw."""
        ready = sorted(self._pending)
        self._pending = []
        return ready
