import math

import numpy as np
import pytest

from agents.credit_tamer import CreditTAMERAgent
from humans.simulated import (
    HumanProfile,
    LogNormalDelay,
    SimulatedHuman,
    UniformDelay,
    ZeroDelay,
    make_delay,
)


def test_lognormal_delay_has_the_requested_mean_and_a_consistent_cdf():
    d = LogNormalDelay(0.5, 0.35)
    xs = np.array([d.sample(np.random.default_rng(i)) for i in range(20_000)])
    assert xs.mean() == pytest.approx(0.5, rel=0.02)
    for q in (0.3, 0.5, 0.8):
        assert d.cdf(q) == pytest.approx((xs <= q).mean(), abs=0.01)
    assert d.cdf(0) == 0 and d.cdf(10) == 1


def test_uniform_and_zero_delay():
    u = UniformDelay(0.2, 0.8)
    assert u.cdf(0.2) == 0 and u.cdf(0.5) == pytest.approx(0.5) and u.cdf(0.8) == 1
    assert ZeroDelay().cdf(0) == 1 and ZeroDelay().cdf(-0.01) == 0
    assert isinstance(make_delay(0), ZeroDelay) and isinstance(make_delay(0.4), LogNormalDelay)


def test_human_delays_clicks_and_delivers_them_in_time_order():
    h = SimulatedHuman(HumanProfile(delay=LogNormalDelay(0.5)), np.random.default_rng(0))
    h.start_episode(0)
    for k in range(10):
        h.observe(k, k * 0.4, 1.0)
    assert h.due(0.0) == []
    evs = h.due(2.0) + h.flush()
    assert len(evs) == 10
    assert [e.time_s for e in evs] == sorted(e.time_s for e in evs)
    assert all(e.time_s > e.target_step * 0.4 for e in evs)


def test_no_comment_means_no_click():
    h = SimulatedHuman(HumanProfile(), np.random.default_rng(0))
    h.start_episode(0)
    h.observe(0, 0.0, 0.0)
    assert h.flush() == [] and h.events == 0


def test_error_rate_flips_about_that_share():
    h = SimulatedHuman(HumanProfile(error_rate=0.2), np.random.default_rng(0))
    h.start_episode(0)
    for k in range(5000):
        h.observe(k, k, 1.0)
    evs = h.flush()
    assert sum(e.value < 0 for e in evs) / len(evs) == pytest.approx(0.2, abs=0.02)
    assert all(e.flipped == (e.value != e.intended) for e in evs)


def test_fatigue_halves_attention_every_half_life():
    p = HumanProfile(fatigue_half_life_episodes=100, fatigue_floor=0.0)
    assert p.attention(0) == 1 and p.attention(100) == pytest.approx(0.5) and p.attention(200) == pytest.approx(0.25)
    assert HumanProfile().attention(10_000) == 1
    assert HumanProfile(fatigue_half_life_episodes=10, fatigue_floor=0.05).attention(10_000) == pytest.approx(0.05)


def _agent(credit, **kw):
    return CreditTAMERAgent(
        10, 2, lr=1.0, epsilon=0.0, credit=credit, step_duration_s=0.4, rng=np.random.default_rng(0), **kw
    )


def test_last_credit_goes_to_the_step_on_screen():
    a = _agent("last")
    for k in range(5):
        a.record_step(k, k, 0)
    ((step, s, act, w),) = a.credit_weights(1.0)  # 1.0 s is inside step 2 (0.8-1.2 s)
    assert (step, w) == (2, 1.0)


def test_window_credit_matches_the_uniform_integral():
    a = _agent("window")
    for k in range(5):
        a.record_step(k, k, 0)
    w = {step: wt for step, _, _, wt in a.credit_weights(1.0)}
    # delay in [0.2, 0.8] -> event at 1.0 s was shown in [0.2, 0.8]: step 0 covers 0.2-0.4, step 1 0.4-0.8
    assert w == pytest.approx({0: 1 / 3, 1: 2 / 3})
    assert sum(w.values()) == pytest.approx(1)


def test_matched_credit_requires_a_delay_model_and_uses_it():
    with pytest.raises(ValueError):
        _agent("matched")
    a = _agent("matched", assumed_delay=ZeroDelay())
    for k in range(3):
        a.record_step(k, k, 0)
    assert [(st, w) for st, *_, w in a.credit_weights(0.5)] == [(1, 1.0)]


def test_matched_credit_is_the_posterior_from_the_delay_density():
    d = LogNormalDelay(0.5, 0.35)
    a = _agent("matched", assumed_delay=d)
    for k in range(5):
        a.record_step(k, k, 0)
    t = 1.0
    w = {st: wt for st, *_, wt in a.credit_weights(t)}
    dens = {k: d.pdf(t - 0.4 * k) for k in range(3)}
    post = {k: v / sum(dens.values()) for k, v in dens.items()}
    kept = {k: v for k, v in post.items() if v >= 0.05}
    assert w == pytest.approx({k: v / sum(kept.values()) for k, v in kept.items()})


def test_negligible_posterior_credit_is_dropped():
    """Tiny leaked credit would make unrated actions look best to a greedy agent."""
    d = LogNormalDelay(0.5, 0.35)
    a = CreditTAMERAgent(40, 2, credit="matched", step_duration_s=0.4, assumed_delay=d, rng=np.random.default_rng(0))
    for k in range(30):
        a.record_step(k, k, 0)
    weights = a.credit_weights(29 * 0.4 + 0.5)
    assert all(w >= 0.05 for *_, w in weights)
    assert sum(w for *_, w in weights) == pytest.approx(1)
    a.give_feedback(1.0, 29 * 0.4 + 0.5)
    assert np.count_nonzero(a.H) == len(weights) < 5


def test_matched_credit_is_nearly_certain_when_steps_are_slow():
    """At 1.6 s per step a 0.5 s reaction always lands in the step it is about."""
    d = LogNormalDelay(0.5, 0.35)
    a = CreditTAMERAgent(10, 2, credit="matched", step_duration_s=1.6, assumed_delay=d, rng=np.random.default_rng(0))
    for k in range(5):
        a.record_step(k, k, 0)
    w = {st: wt for st, *_, wt in a.credit_weights(2 * 1.6 + 0.5)}
    assert w[2] > 0.99


def test_joint_update_moves_credited_pairs_toward_the_feedback():
    a = _agent("window")
    for k in range(5):
        a.record_step(k, k, 0)
    a.give_feedback(1.0, 1.0, target_step=1)
    # H_hat was 0, delta = 1; each pair moves by lr * w * delta
    assert a.H[0, 0] == pytest.approx(1 / 3) and a.H[1, 0] == pytest.approx(2 / 3)
    assert a.get_statistics()["credit_on_target"] == pytest.approx(2 / 3)


def test_live_times_override_the_fixed_pace():
    a = _agent("window")
    a.record_step(0, 0, 0, shown_at_s=100.0)
    a.record_step(1, 1, 0, shown_at_s=100.5)
    a.record_step(2, 2, 0, shown_at_s=101.5)
    w = {st: wt for st, *_, wt in a.credit_weights(101.0)}
    # click at 101.0, delay 0.2-0.8 -> shown between 100.2 and 100.8: step 0 (100.0-100.5) gets 0.3 s, step 1 0.3 s
    assert w == pytest.approx({0: 0.5, 1: 0.5})


def test_slow_click_outside_the_window_falls_back_to_the_step_on_screen():
    a = _agent("window")
    a.record_step(0, 0, 0)
    assert [(st, w) for st, *_, w in a.credit_weights(5.0)] == [(0, 1.0)]


def test_unknown_credit_mode_rejected():
    with pytest.raises(ValueError):
        _agent("nope")


def test_math_sanity_of_lognormal_mu():
    d = LogNormalDelay(0.5, 0.35)
    assert math.exp(d.mu + d.sigma**2 / 2) == pytest.approx(0.5)
