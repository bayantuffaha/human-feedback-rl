"""Regression tests for the bugs found in the original repo."""

import gymnasium as gym
import numpy as np
import pytest

from agents.tamer import TAMERAgent
from feedback.cliffwalking.binary_feedback import CliffBinaryFeedback
from feedback.cliffwalking.multilevel_feedback import CliffMultilevelFeedback, CliffSparseMultilevelFeedback
from feedback.cliffwalking.pattern_feedback import CliffPatternFeedback
from utils.training import train_agent

ALL_CLIFF = [CliffBinaryFeedback, CliffMultilevelFeedback, CliffSparseMultilevelFeedback, CliffPatternFeedback]


def test_train_agent_runs():
    """utils/training.py imported a module that did not exist (agents.policy_tamer)."""
    env = gym.make("CliffWalking-v1")
    returns = train_agent(env, TAMERAgent(env), CliffBinaryFeedback(), n_episodes=3, seed=0)
    assert len(returns) == 3


def test_multilevel_returns_a_number():
    """CliffMultilevelFeedback.compute had no return statement."""
    assert CliffMultilevelFeedback().compute(36, 0, 24, -1, history={}) == pytest.approx(1.0)


def test_sparse_multilevel_accepts_the_training_loop_arguments():
    """compute() had no `reward` parameter but the loop passes one."""
    CliffSparseMultilevelFeedback().compute(obs=36, action=0, next_obs=24, reward=-1, history={})


@pytest.mark.parametrize("cls", ALL_CLIFF)
def test_every_cliff_fall_is_punished(cls):
    """Gymnasium returns a fallen agent to the start, so next_obs is never a cliff cell.

    Before the fix, Binary punished about a third of falls and Pattern about half.
    """
    env = gym.make("CliffWalking-v1")
    fb = cls()
    rng = np.random.default_rng(0)
    falls = 0
    for row in range(3):
        for col in range(12):
            for action in range(4):
                s = row * 12 + col
                env.reset(seed=0)
                env.unwrapped.s = s
                ns, r, *_ = env.step(action)
                if r == -100:
                    falls += 1
                    hist = {
                        "recent_actions": [int(a) for a in rng.integers(4, size=5)],
                        "recent_states": [int(x) for x in rng.integers(36, size=5)],
                    }
                    assert fb.compute(obs=s, action=action, next_obs=ns, reward=r, history=hist) < 0
    # the step into the cliff from the start state
    env.reset(seed=0)
    ns, r, *_ = env.step(1)
    assert r == -100 and ns == 36
    assert fb.compute(obs=36, action=1, next_obs=ns, reward=r, history={}) < 0
    assert falls == 10  # stepping DOWN from each of the 10 cells above the cliff


def test_same_seed_same_result():
    """Only NumPy was seeded; the environment and its action space were not."""

    def run():
        np.random.seed(0)
        env = gym.make("Taxi-v4")
        return train_agent(
            env,
            TAMERAgent(env, epsilon=0.1),
            __import__("feedback.taxi.binary_feedback", fromlist=["x"]).TaxiBinaryFeedback(),
            n_episodes=20,
            seed=0,
        )

    assert np.array_equal(run(), run())
