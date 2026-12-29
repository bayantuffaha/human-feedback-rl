# Human Feedback in Reinforcement Learning
### Feedback structure, reaction delay, credit assignment and real-time training with TAMER

This project studies how **human feedback** shapes learning in
**TAMER** agents (Training an Agent Manually via Evaluative Reinforcement; Knox & Stone, 2009),
which learn only from a trainer's evaluations, with no environment reward.

It has two parts:

1. **Feedback structure** (the original course project): how event-based, navigation-guided
   and pattern-based feedback compare in Cliff Walking and Taxi.
2. **Realistic humans** (added in v0.2): real trainers react late, make mistakes and get
   tired. A simulated human with reaction delay, wrong-sign clicks and fatigue, TAMER credit
   assignment, a 6,600-run experiment, and a **live demo where you train the agent yourself**.

```bash
pip install -e ".[demo]"
streamlit run streamlit_app.py      # train an agent with your own clicks
```

## Key findings

From the original study (re-run after the bug fixes below):
- **Navigation-guided (dense) feedback learns fastest** in both environments; event-based
  (sparse) feedback mostly fails.
- **Numeric granularity can be irrelevant by construction.** In Taxi, sparse binary (±1) and
  sparse multilevel (±1, ±2) feedback give *identical* results on every seed: no state has two
  actions with positive feedback of different sizes, so a greedy agent makes the same choices.

From the realistic-human experiments (dense feedback, mean over 3 feedback types × 2
environments × 20 seeds):
- **A human-like reaction delay breaks naive TAMER.** Success drops from **97%** with instant
  feedback to **39%** at a 0.5 s average delay and **4%** at 1 s.
- **Credit assignment recovers most of it.** Spreading each click over the steps the human was
  probably reacting to keeps success at **76%** (0.5 s) and **69%** (1 s).
- **TAMER's fixed credit window only works for trainers who match its assumption.** It
  scores **9%** with instant feedback and **12%** at 1.5 s, against 74% at 0.75 s. Calibrating
  to the person matters.
- **Slowing the agent down is as effective as credit assignment.** At 1.6 s per step, naive
  TAMER reaches **96%**. Credit assignment matters when the agent is fast: at 0.2 s per step it
  scores 68% vs 4%.
- **Tiny misplaced credit can wreck a greedy agent.** Leaked credit of one-millionth made
  never-rated actions look best; ignoring credit below 5% fixed it (Taxi, binary feedback, 1.6 s per step: 40% → 95%).
- **Mistakes and fatigue cost steadily.** 10% wrong-sign clicks cut success from 61% to 53%,
  30% to 11%. A trainer whose feedback halves every 50 episodes hurts Taxi (57% → 18%) but not
  Cliff Walking, which is learned early.
- **Credit assignment does not rescue sparse feedback** (at most 17% success at any delay).

---

## Part 1: Feedback structure

### Environments
Gymnasium Toy Text: **Cliff Walking** (`CliffWalking-v1`, reach the goal without falling) and
**Taxi** (`Taxi-v4`, pick up and drop off a passenger).

### Feedback strategies
Five synthetic feedback functions stand in for a human trainer:

| Strategy | What it rewards |
|---|---|
| **Binary dense** | ±1 for moves along / away from a good route (navigation-guided) |
| **Binary sparse** | ±1 only for milestone events (goal, fall, pickup, illegal action) |
| **Multilevel dense** | −2…+2 graded version of binary dense |
| **Multilevel sparse** | −2…+2 graded version of binary sparse |
| **Pattern-based** | evaluates short behaviour patterns (progress, loops, oscillation) |

A **Q-learning** agent trained on the environment reward is the baseline.

### Results

![Cliff Walking learning curves](results/cliffwalking/figures/learning_curves_fixed.png)
![Taxi learning curves](results/taxi/figures/learning_curves_fixed.png)

Mean ± standard error; Cliff Walking 20 seeds, Taxi 10 seeds. All methods are plotted.

| Mean return, last 50 episodes | Cliff Walking | Taxi |
|---|---|---|
| Q-learning | −47 | **+2** |
| Binary dense | **−23** | −7 |
| Multilevel dense | −24 | **−7** |
| Pattern-based | −27 | −11 |
| Multilevel sparse | −212 | −167 |
| Binary sparse | −296 | −167 |

Dense feedback reaches good behaviour within a few dozen episodes. In Cliff Walking it beats
Q-learning's exploration-heavy returns; in Taxi, Q-learning eventually does slightly better.

### Learned policies (qualitative)

These GIFs were recorded by the original author before the fixes in v0.2 (the Cliff Walking
fall bug affected the dense and pattern feedback functions).

| | |
|---|---|
| Cliff, binary dense: safe upper path ![](results/cliffwalking/gifs/cliffwalking_binary.gif) | Cliff, pattern-based: closer to the cliff first ![](results/cliffwalking/gifs/cliffwalking_pattern.gif) |
| Taxi, binary dense: completes the task with some oscillation ![](results/taxi/gifs/taxi_binary.gif) | Taxi, multilevel sparse: repeated illegal drop-offs ![](results/taxi/gifs/taxi_multilevel_sparse.gif) |

---

## Part 2: Realistic human feedback

### The problem

The feedback functions above are perfect and instant. A real trainer:
- **reacts late.** A click about step *k* lands a few hundred milliseconds later, often while a
  later step is on screen;
- **makes mistakes.** Some clicks have the wrong sign;
- **gets tired.** They comment less as training goes on.

### What was added

| Component | File | What it does |
|---|---|---|
| Simulated human | `humans/simulated.py` | Wraps any feedback function. Log-normal reaction delay, wrong-sign rate, fatigue (commenting probability halves every *N* episodes) |
| Credit-assignment TAMER | `agents/credit_tamer.py` | Spreads each click over recent steps; learns only when feedback arrives (as in TAMER) |
| Training loop | `utils/human_training.py` | Agent moves at a fixed pace; clicks are delivered when they land; greedy policy evaluated after training |
| Experiment | `experiments/human_factors.py` | 6,600 runs: delay, agent speed, mistakes, fatigue; CSVs + figures |
| Live demo | `streamlit_app.py` | You are the trainer, with real clicks and your measured reaction time |

**Credit modes**

| Mode | Assumption | Weight on recent step *i* for a click at time *t* |
|---|---|---|
| `last` (naive) | The click is about whatever is on screen | 1 for the step on screen |
| `window` (original TAMER) | Delay ~ Uniform(0.2, 0.8) s; the human may react to any moment of a step | F(t − startᵢ) − F(t − endᵢ) |
| `matched` (posterior) | The human reacts to the moment a step appears, with a known delay distribution *f* | ∝ f(t − startᵢ), steps under 5% dropped |

The `matched` mode is the Bayesian posterior for the human the simulator models (and the live
demo measures), so it is the best credit assignment possible here given the delay distribution.
The agent updates the credited steps jointly, as in TAMER: Ĥ = Σ cᵢ H(sᵢ, aᵢ),
δ = h − Ĥ, H(sᵢ, aᵢ) += α cᵢ δ.

**Setup:** the agent moves one step every 0.4 s by default; the default human has a 0.5 s mean
delay (log-normal, σ = 0.35; about 90% of reactions between 0.28 and 0.84 s). Success = share of
20 evaluation episodes the greedy policy completes after training (Cliff Walking 500 training
episodes, Taxi 1,000). 20 seeds per condition, 95% confidence intervals.

### Results

**Reaction delay.** Naive TAMER collapses once the delay approaches one step. Posterior credit
holds up across delays; TAMER's fixed window works only near its 0.2–0.8 s assumption.

![Delay](results/human_factors/figures/delay.png)

| Mean reaction delay | No credit assignment | TAMER window | Posterior credit |
|---|---|---|---|
| 0 s (instant) | 0.97 | 0.09 | 0.97 |
| 0.25 s | **0.86** | 0.04 | 0.78 |
| 0.5 s | 0.39 | 0.61 | **0.76** |
| 0.75 s | 0.06 | **0.74** | 0.71 |
| 1.0 s | 0.04 | 0.52 | **0.69** |
| 1.5 s | 0.02 | 0.12 | **0.63** |

Dense feedback, success rate averaged over 3 feedback types × 2 environments; ±0.01–0.08 (95% CI).
Even the posterior puts only 70% of the credit on the right step at 0.5 s and 38% at 1 s:
reaction times vary by more than one step, so the timing alone cannot say which step a click
was about. A diagnostic that always credits the intended step reached 100% success at both
delays I tested it on (0.5 s and 1 s; Cliff Walking binary and Taxi multilevel, 10 seeds), so
the remaining gap there is credit-assignment error, not delay as such.

**Agent speed.** With a 0.5 s delay, slowing the agent down fixes naive TAMER: the click then
lands during the step it is about. Credit assignment matters when the agent is fast.

![Speed](results/human_factors/figures/speed.png)

| Seconds per step | No credit assignment | TAMER window | Posterior credit |
|---|---|---|---|
| 0.2 | 0.04 | 0.58 | **0.68** |
| 0.4 | 0.39 | 0.61 | **0.76** |
| 0.8 | **0.86** | 0.59 | 0.78 |
| 1.6 | **0.96** | 0.61 | **0.96** |

The fixed window stays near 0.6 at slow speeds because it assumes a click may be about any
moment of a step, so it keeps sending credit to the previous step. Posterior credit at
0.8 s/step dips in Taxi (binary and multilevel); I have not found the cause.

**Credit leakage.** The first version of posterior credit kept every non-zero weight. Because
the delay distribution has a long tail, every recent step received some tiny weight. TAMER acts
greedily and untried actions sit at exactly 0, so a leaked +0.000001 made an unrated action look
best, and nothing ever corrected it. Dropping credit below 5% (chosen before testing, not tuned)
fixed this: Taxi with binary feedback at 1.6 s/step went from 0.40 to 0.95 (20 seeds), with
99.98% of the credit on the right step in both versions.

**Mistakes.** Every 10% of wrong-sign clicks costs success steadily; the TAMER window stays
ahead of naive credit in 4 of 6 settings.

![Noise](results/human_factors/figures/noise.png)

| Wrong-sign clicks | No credit assignment | TAMER window |
|---|---|---|
| 0% | 0.39 | 0.61 |
| 10% | 0.24 | 0.53 |
| 20% | 0.15 | 0.31 |
| 30% | 0.04 | 0.11 |

**Fatigue.** A tiring trainer hurts Taxi, which needs feedback for hundreds of episodes
(success 0.57 → 0.18 when feedback halves every 50 episodes), but not Cliff Walking, which is
learned in the first few dozen episodes.

![Fatigue](results/human_factors/figures/fatigue.png)

**Sparse feedback.** Credit assignment does not help event-based feedback (at most 17% success
at any delay, against 45% with instant feedback). A likely reason: dense feedback gives
neighbouring steps their own evaluations, which correct credit that was spread onto them;
sparse feedback leaves misplaced credit uncorrected.

**Exceptions.** Taxi with multilevel feedback is the one setting where posterior credit is not
clearly better (0.52 vs 0.49 for naive at 0.5 s; 0.24 vs 0.48 for the window at 1 s).

---

## Live demo: train it yourself

```bash
pip install -e ".[demo]"
streamlit run streamlit_app.py
```

- Press **Play**, watch the taxi (or the cliff walker), and click **👍 Good** / **👎 Bad**.
  There is no reward: the agent learns only from you.
- Every click is timestamped and credited to the steps you were probably reacting to. The
  feedback table shows which steps got how much credit.
- **Calibrate** measures your own reaction delay (including the app's latency) in five trials;
  choose "Calibrated to my reaction time" and the agent uses your posterior.
- Change the agent's speed to feel the finding above: at 0.5 steps per second even naive
  credit works; at 3 steps per second it doesn't.
- **Download my feedback (CSV)** saves real human feedback for analysis.

---

## Reproduce

```bash
pip install -r requirements.txt          # tested versions
pip install -e ".[dev]"
pytest                                   # 30 tests, a few seconds
python -m experiments.human_factors      # full sweep, about 33 min on 10 cores
python -m experiments.human_factors --quick
jupyter notebook experiments/            # original feedback-structure notebooks
```

Results are deterministic per seed: the NumPy generator, the environment, its action space,
the agent and the simulated human are all seeded. Raw results are in
`results/human_factors/runs.csv` (one row per run) and `summary.csv` (mean and 95% CI per
condition).

---

## Changes from the original project

Bugs found and fixed, each with a regression test (`tests/test_bugfixes.py`):

| Problem | Effect | Fix |
|---|---|---|
| `utils/training.py` imported a module that did not exist (`agents.policy_tamer`) | Both notebooks crashed on the first training call | Removed the import and the unused hybrid loop |
| `CliffMultilevelFeedback.compute` had no `return` | Returned `None`; training crashed | Added the return |
| `CliffSparseMultilevelFeedback.compute` had no `reward` parameter | Crashed on the first step | Matched the common signature |
| Cliff falls were detected with `next_obs in CLIFF_STATES`, but Gymnasium returns a fallen agent to the start | Binary feedback punished about 1 in 3 falls, pattern feedback about 1 in 2 | Detect the fall from the −100 reward |
| Only NumPy was seeded | Same seed, different results | Seed the environment and its action space |
| Unpinned dependencies; `Taxi-v3` removed in Gymnasium 1.4 | Taxi notebook failed on a fresh install | `Taxi-v4` (same dynamics), pinned `requirements.txt`, `pyproject.toml` |
| The Cliff Walking plot left out the two sparse methods and clipped the y-axis | The figure hid the methods the README compared against | All methods plotted |

The original README said both environments used 20 seeds; the Taxi notebook uses 10, as stated above.

## Layout

```
agents/        tamer.py, qlearning.py (original); credit_tamer.py (new)
feedback/      synthetic feedback functions for Cliff Walking and Taxi
humans/        simulated.py: delay, mistakes, fatigue (new)
utils/         training.py (original loop); human_training.py (new)
experiments/   original notebooks; human_factors.py + plots.py (new)
results/       original figures and GIFs; *_fixed.png; human_factors/ (new)
streamlit_app.py   live human-in-the-loop demo (new)
tests/         30 tests (new)
report/        original course report (PDF)
```

## Limitations

- All offline results use **simulated** humans; the delay model (log-normal, mean 0.5 s) is
  plausible but not fitted to real trainers. The demo can collect real feedback to check it.
- The feedback functions encode the designers' idea of good behaviour, so dense feedback gives
  the agent much more information than sparse feedback, not just a different structure.
- "Feedback per episode" in the notebooks counts the sparse functions' −0.1 step penalty as
  feedback on every step, which inflates their counts.
- Tabular agents on two small grid worlds; results may not transfer to larger tasks.

## Credits

Original project by **Bayan Tuffaha** (course project in Reinforcement Learning, co-authored
report in `report/final_report.pdf`): agents, feedback functions, training loops, notebooks
and Part 1. v0.2 fixes the bugs above and adds the realistic-human model, credit assignment,
the human-factors experiments, the live demo, tests and packaging.

## References

- Knox, W. B., & Stone, P. (2009). *Interactively Shaping Agents via Human Reinforcement: The TAMER Framework.* K-CAP.
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction.*
