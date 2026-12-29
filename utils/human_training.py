"""
Training loop for a TAMER agent taught by a simulated human (humans/simulated.py).

Per step k (shown on screen from k*dt to (k+1)*dt):
  1. the agent acts; the step is recorded for credit assignment
  2. the oracle feedback function judges the step (what a human *would* say)
  3. the simulated human turns that into a delayed / noisy / maybe-skipped click
  4. every click that lands before the next step starts is delivered to the agent
At the end of an episode the clicks still in flight are delivered.

After training, the greedy policy is evaluated on fixed evaluation seeds.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from agents.credit_tamer import CreditTAMERAgent
from humans.simulated import HumanProfile, SimulatedHuman


def evaluate_greedy(env, agent, episodes: int = 20, max_steps: int = 200, seed: int = 10_000) -> dict:
    """Success rate and mean return of the greedy policy (no exploration, no learning)."""
    successes, returns = 0, []
    for i in range(episodes):
        state, _ = env.reset(seed=seed + i)
        total = 0.0
        for _ in range(max_steps):
            state, r, term, trunc, _ = env.step(agent.act(state, greedy=True))
            total += r
            if term or trunc:
                break
        successes += bool(term)  # Cliff: reached the goal. Taxi: delivered the passenger.
        returns.append(total)
    return {"success_rate": successes / episodes, "mean_return": float(np.mean(returns))}


def train_with_human(
    env_id: str,
    feedback_fn,
    profile: HumanProfile,
    credit: str = "window",
    n_episodes: int = 500,
    seed: int = 0,
    step_duration_s: float = 0.4,
    lr: float = 0.5,
    epsilon: float = 0.1,
    max_steps: int = 200,
    eval_episodes: int = 20,
) -> dict:
    np.random.seed(seed)  # feedback functions draw their sparsity from NumPy's global RNG
    env = gym.make(env_id)
    env.action_space.seed(seed)
    agent = CreditTAMERAgent(
        env.observation_space.n,
        env.action_space.n,
        lr=lr,
        epsilon=epsilon,
        credit=credit,
        step_duration_s=step_duration_s,
        assumed_delay=profile.delay if credit == "matched" else None,
        rng=np.random.default_rng([seed, 1]),
    )
    human = SimulatedHuman(profile, np.random.default_rng([seed, 2]))
    dt = step_duration_s

    returns = np.zeros(n_episodes)
    for ep in range(n_episodes):
        state, _ = env.reset(seed=seed if ep == 0 else None)
        agent.start_episode()
        human.start_episode(ep)
        if hasattr(feedback_fn, "reset_episode"):
            feedback_fn.reset_episode()
        history = {"recent_actions": [], "recent_states": []}
        total = 0.0
        for k in range(max_steps):
            action = agent.act(state)
            agent.record_step(k, state, action)
            next_state, reward, term, trunc, _ = env.step(action)
            total += reward

            history["recent_states"].append(state)
            history["recent_actions"].append(action)
            if len(history["recent_states"]) > 10:
                history["recent_states"].pop(0)
                history["recent_actions"].pop(0)

            oracle = feedback_fn.compute(obs=state, action=action, next_obs=next_state, reward=reward, history=history)
            human.observe(k, k * dt, oracle)
            for ev in human.due((k + 1) * dt):
                agent.give_feedback(ev.value, ev.time_s, ev.target_step)

            state = next_state
            if term or trunc:
                break
        for ev in human.flush():
            agent.give_feedback(ev.value, ev.time_s, ev.target_step)
        returns[ep] = total

    result = evaluate_greedy(env, agent, eval_episodes, max_steps)
    stats = agent.get_statistics()
    return {
        "returns": returns,
        "eval_success": result["success_rate"],
        "eval_return": result["mean_return"],
        "feedback_events": human.events,
        "flipped": human.flipped,
        "skipped_by_fatigue": human.skipped_by_fatigue,
        "credit_on_target": stats["credit_on_target"],
    }
