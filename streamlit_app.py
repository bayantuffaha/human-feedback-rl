"""
Live human-in-the-loop TAMER: you are the trainer.

    streamlit run streamlit_app.py

Watch the agent and click Good / Bad. Your clicks are real, delayed human
feedback: the app timestamps each one and uses credit assignment to decide
which recent steps it was about. Calibrate first to measure your own reaction
delay, and the agent will use it.
"""

from __future__ import annotations

import csv
import io
import math
import os
import random
import time
import warnings

# Gymnasium renders with pygame, which initialises a display. Streamlit runs this
# script in a worker thread, and on macOS a real display there crashes the process
# (Cocoa must start on the main thread). Frames are drawn off-screen either way.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402

from agents.credit_tamer import CreditTAMERAgent  # noqa: E402
from humans.simulated import LogNormalDelay  # noqa: E402

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Train an agent with your feedback", page_icon="🚕", layout="wide")

ENVS = {
    "Taxi": ("Taxi-v4", ["South", "North", "East", "West", "Pick up", "Drop off"]),
    "Cliff Walking": ("CliffWalking-v1", ["Up", "Right", "Down", "Left"]),
}
CREDIT_LABELS = {
    "last": "None: credit the step on screen",
    "window": "TAMER window (0.2-0.8 s)",
    "matched": "Calibrated to my reaction time",
}
CALIBRATION_TRIALS = 5
now = time.monotonic


# ---------------------------------------------------------------- state


def new_session(env_name: str, credit: str, lr: float, epsilon: float, speed: float) -> None:
    env_id, _ = ENVS[env_name]
    env = gym.make(env_id, render_mode="rgb_array")
    state, _ = env.reset(seed=random.randrange(10_000))
    delay = st.session_state.get("calibrated_delay")
    agent = CreditTAMERAgent(
        env.observation_space.n,
        env.action_space.n,
        lr=lr,
        epsilon=epsilon,
        credit=credit if (credit != "matched" or delay) else "window",
        step_duration_s=1 / speed,
        assumed_delay=delay if credit == "matched" else None,
        history_steps=40,
    )
    st.session_state.update(
        env=env,
        agent=agent,
        state=state,
        step=0,
        last_step_at=0.0,
        done=False,
        episode=1,
        episode_return=0.0,
        returns=[],
        successes=0,
        log=[],
        last_action=None,
        config=(env_name, credit, lr, epsilon, speed),
    )


def advance() -> None:
    """Take one step (or start a new episode if the last one ended)."""
    s = st.session_state
    if s.done:
        s.returns.append(s.episode_return)
        s.state, _ = s.env.reset()
        s.done, s.episode_return, s.last_action = False, 0.0, None
        s.episode += 1
    action = s.agent.act(s.state)
    s.agent.record_step(s.step, s.state, action, shown_at_s=now())
    s.state, reward, term, trunc, _ = s.env.step(action)
    s.episode_return += reward
    s.done = term or trunc
    s.successes += bool(term)
    s.last_action, s.step, s.last_step_at = action, s.step + 1, now()


def feedback(value: float) -> None:
    """Button callback: runs as soon as the click reaches the server."""
    s = st.session_state
    t = now()
    weights = s.agent.credit_weights(t)
    s.agent.give_feedback(value, t)
    on_screen = max((r[0] for r in s.agent._recent if r[3] <= t), default=None)
    s.log.append(
        {
            "time_s": round(t - s.started_at, 3),
            "feedback": value,
            "step_on_screen": on_screen,
            "credited": ", ".join(f"step {st_}: {w:.0%}" for st_, _, _, w in weights),
        }
    )


# ---------------------------------------------------------------- calibration


def calibration() -> None:
    s = st.session_state
    st.subheader("Measure your reaction delay")
    st.write(
        f"Click **Now!** as soon as the square turns green. {CALIBRATION_TRIALS} trials. "
        "This measures your delay including the app's own latency, which is exactly "
        "the delay your Good/Bad clicks will have."
    )
    if st.button("Start calibration", disabled=s.get("cal_active", False)):
        s.update(cal_active=True, cal_delays=[], cal_go_at=now() + random.uniform(1.0, 3.0), cal_shown_at=None)

    @st.fragment(run_every=0.1 if s.get("cal_active") else None)
    def trial():
        if not s.get("cal_active"):
            return
        t = now()
        if s.cal_shown_at is None and t >= s.cal_go_at:
            s.cal_shown_at = t
        green = s.cal_shown_at is not None
        st.markdown(
            f"<div style='width:120px;height:120px;border-radius:12px;background:"
            f"{'#0aac23' if green else '#e7e7e7'}'></div>",
            unsafe_allow_html=True,
        )

        def click():
            if s.cal_shown_at is None:
                st.toast("Too early: wait for green.")
                s.cal_go_at = now() + random.uniform(1.0, 3.0)
                return
            s.cal_delays.append(now() - s.cal_shown_at)
            s.cal_shown_at, s.cal_go_at = None, now() + random.uniform(1.0, 3.0)
            if len(s.cal_delays) >= CALIBRATION_TRIALS:
                d = np.array(s.cal_delays)
                logd = np.log(np.clip(d, 0.05, None))
                sigma = float(max(logd.std(ddof=1), 0.15))
                mean = float(math.exp(logd.mean() + sigma**2 / 2))
                s.calibrated_delay = LogNormalDelay(mean, sigma)
                s.cal_active = False
                s.config = None  # rebuild the agent with the new delay model

        st.button("Now!", on_click=click, type="primary", key="cal_click")
        st.caption(f"Trial {len(s.cal_delays) + 1} of {CALIBRATION_TRIALS}")

    trial()
    d = s.get("calibrated_delay")
    if d:
        st.success(
            f"Your delay: mean {d.mean_s * 1000:.0f} ms (log-spread {d.sigma:.2f}). "
            "Choose 'Calibrated to my reaction time' in the sidebar to use it."
        )


# ---------------------------------------------------------------- layout

with st.sidebar:
    st.header("Settings")
    env_name = st.selectbox("Environment", list(ENVS))
    credit = st.radio("Credit assignment", list(CREDIT_LABELS), format_func=CREDIT_LABELS.get, index=1)
    if credit == "matched" and not st.session_state.get("calibrated_delay"):
        st.warning("Not calibrated yet: using the TAMER window until you calibrate.")
    speed = st.select_slider("Agent speed (steps per second)", [0.5, 1.0, 1.5, 2.0, 3.0], value=1.0)
    epsilon = st.slider("Exploration (random actions)", 0.0, 0.5, 0.1, 0.05)
    lr = st.slider("Learning rate", 0.1, 1.0, 0.5, 0.1)
    reset = st.button("Reset agent")
    st.caption("Changing environment, credit, speed or learning rate resets the agent.")

s = st.session_state
s.setdefault("started_at", now())
config = (env_name, credit, lr, epsilon, speed)
if reset or s.get("config") is None or s.config[:3] != config[:3] or s.config[4] != speed:
    new_session(*config)
    s.playing = False
elif s.config[3] != epsilon:
    s.agent.epsilon, s.config = epsilon, config

st.title("Train an agent with your own feedback")
st.write(
    "Press **Play**, watch the agent, and click **Good** or **Bad** about what it just did. "
    "The agent has no reward signal: it learns only from you. Your clicks arrive a few hundred "
    "milliseconds late, so credit assignment spreads each one over the steps you were probably "
    "reacting to."
)

train_tab, calibrate_tab, about_tab = st.tabs(["Train", "Calibrate", "How it works"])

with train_tab:
    controls = st.columns([1, 1, 4])
    if controls[0].button("⏸ Pause" if s.get("playing") else "▶ Play", width="stretch"):
        s.playing = not s.get("playing")
        st.rerun()
    controls[1].button("Step ⏭", on_click=advance, disabled=s.get("playing"), width="stretch")

    @st.fragment(run_every=1 / speed if s.get("playing") else None)
    def live():
        if s.get("playing") and now() - s.last_step_at >= 0.9 / speed:
            advance()
        left, right = st.columns([3, 2])
        with left:
            st.image(s.env.render(), width="stretch")
            b1, b2 = st.columns(2)
            b1.button("👍 Good", on_click=feedback, args=(1.0,), width="stretch", type="primary")
            b2.button("👎 Bad", on_click=feedback, args=(-1.0,), width="stretch")
        with right:
            names = ENVS[env_name][1]
            last = names[s.last_action] if s.last_action is not None else "-"
            st.metric("Last action", last)
            c1, c2, c3 = st.columns(3)
            c1.metric("Episode", s.episode)
            c2.metric("Successes", s.successes)
            c3.metric("Feedback given", len(s.log))
            prefs = s.agent.H[s.state]
            st.caption("What the agent expects you to say about each action here")
            st.bar_chart({"predicted feedback": dict(zip(names, prefs.round(2)))}, horizontal=True, height=220)
            if s.returns:
                st.caption("Return per finished episode")
                st.line_chart(s.returns, height=150)

    live()

    if s.log:
        st.subheader("Your feedback")
        st.dataframe(s.log[::-1], width="stretch", height=220)
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(s.log[0]))
        w.writeheader()
        w.writerows(s.log)
        st.download_button("Download my feedback (CSV)", buf.getvalue(), "my_feedback.csv", "text/csv")

with calibrate_tab:
    calibration()

with about_tab:
    st.markdown(
        """
**TAMER** (Knox & Stone, 2009) learns a model *H(s, a)* of the feedback a human would give
for each action, and acts greedily on it. There is no environment reward.

**The problem with real humans** is timing. You react to what you see a few hundred
milliseconds later, often after the agent has already moved again. Crediting the step on
screen when the click lands teaches the agent about the wrong action.

**Credit assignment** spreads each click over recent steps in proportion to how likely your
reaction delay is to have put the click where it landed. The *window* option is TAMER's
fixed 0.2-0.8 s assumption. *Calibrated* uses your measured delay.

**Tip:** slow the agent down. The offline experiments in this repo show that the agent's
speed relative to your reaction time decides how much delayed feedback hurts.
        """
    )
