from pathlib import Path

import numpy as np

from experiments.human_factors import conditions, mean_ci, run_one, summarize
from feedback.cliffwalking.binary_feedback import CliffBinaryFeedback
from humans.simulated import HumanProfile, make_delay
from utils.human_training import train_with_human

ROOT = Path(__file__).resolve().parent.parent


def test_instant_feedback_learns_cliff_walking():
    r = train_with_human("CliffWalking-v1", CliffBinaryFeedback(), HumanProfile(), "last", n_episodes=150, seed=0)
    assert r["eval_success"] == 1.0
    assert r["credit_on_target"] == 1.0


def test_training_is_reproducible():
    kw = dict(profile=HumanProfile(delay=make_delay(0.5), error_rate=0.1), credit="window", n_episodes=40, seed=3)
    a = train_with_human(
        "Taxi-v4", __import__("feedback.taxi.pattern_feedback", fromlist=["x"]).TaxiPatternFeedback(), **kw
    )
    b = train_with_human(
        "Taxi-v4", __import__("feedback.taxi.pattern_feedback", fromlist=["x"]).TaxiPatternFeedback(), **kw
    )
    assert np.array_equal(a["returns"], b["returns"]) and a["eval_success"] == b["eval_success"]


def test_delay_without_credit_assignment_misattributes_feedback():
    r = train_with_human(
        "CliffWalking-v1", CliffBinaryFeedback(), HumanProfile(delay=make_delay(1.0)), "last", n_episodes=50, seed=0
    )
    assert r["credit_on_target"] < 0.1


def test_sweep_plumbing():
    conds = conditions(range(1))
    assert {c["experiment"] for c in conds} == {"delay", "speed", "noise", "fatigue"}
    c = next(c for c in conds if c["env"] == "CliffWalking-v1" and c["experiment"] == "noise")
    row = run_one(c)
    assert 0 <= row["eval_success"] <= 1
    s = summarize([row, {**row, "seed": 1}])
    assert s[0]["n_seeds"] == 2
    m, h = mean_ci([1.0, 2.0, 3.0])
    assert m == 2 and abs(h - 4.303 / 3**0.5) < 1e-3


def test_streamlit_app_trains_from_clicks():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception
    for _ in range(3):
        next(b for b in at.button if b.label.startswith("Step")).click().run()
    next(b for b in at.button if "Good" in b.label).click().run()
    assert not at.exception
    assert at.session_state.step == 3
    assert at.session_state.agent.feedback_count == 1
    assert len(at.session_state.log) == 1
