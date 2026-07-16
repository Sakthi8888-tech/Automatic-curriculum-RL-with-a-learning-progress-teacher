# FlowRL: Automatic Curriculum Generation via a Learning-Progress Teacher

A from-scratch reinforcement learning project that trains a **teacher agent**
to choose which tasks a **student agent** should practice next — based on
where the student is *currently improving fastest* — and compares it against
fixed and random curricula on a procedurally generated maze-navigation task.

No external ML frameworks (no PyTorch/TensorFlow/Gym). The DQN's neural
network, replay buffer, target network, and the bandit-based teacher are all
implemented from scratch in NumPy.

## Motivation

Most RL tutorials train an agent on one fixed task. In the real world (and in
research on automatic curriculum learning — Matiisen et al. 2017,
Portelas et al. 2020's ALP-GMM, POET), the interesting problem is *what task
should the agent train on next* to learn as efficiently as possible. Training
only on easy tasks wastes time; training only on hard tasks can starve the
agent of learning signal (it never succeeds, so there's nothing to learn
from). The idea explored here: let a **teacher** dynamically pick task
difficulty based on the student's *learning progress*, not raw performance.

## How it works

**Environment** (`gridworld.py`): a 6×6 grid maze with a fixed start/goal and
randomly placed walls. Difficulty is controlled by wall density across 5
levels (0.05 → 0.45). Every maze is checked for solvability via BFS. A pool
of many distinct mazes is pre-generated per difficulty level so the student
must learn a *generalizable* navigation policy, not memorize one layout.

**Student** (`dqn_agent.py`, `neural_net.py`): a DQN agent with an
experience replay buffer, a target network, and epsilon-greedy exploration.
The Q-network is a 2-layer MLP with ReLU activations and Adam updates,
implemented by hand (forward + backward pass) in `neural_net.py`.

**Teacher** (`teacher.py`): a UCB1 multi-armed bandit over the 5 difficulty
levels. Instead of maximizing raw success rate, each arm's value is the
student's *absolute learning progress* — the change in success rate on that
difficulty level between recent attempts. This nudges the teacher to keep
serving whichever difficulty the student is currently improving on fastest
(their rough "zone of proximal difficulty"), rather than fixating on
whatever is easiest or hardest.

Three baselines are compared against the teacher: a random curriculum,
always-easy, and always-hard.

## Results

All four strategies train the *same* DQN student architecture for the same
number of episodes (3,000), evaluated periodically on a fixed, held-out test
set spanning all five difficulty levels.

![Learning curves](plots/learning_curves.png)

| Strategy | Avg. success rate over training | Final (last 10 evals) | Best reached |
|---|---|---|---|
| **Learning-progress teacher** | **0.194** | **0.245** | **0.307** |
| Random curriculum | 0.175 | 0.177 | 0.280 |
| Fixed: easy only | 0.113 | 0.176 | 0.200 |
| Fixed: hard only | 0.033 | 0.043 | 0.093 |

![Serve distribution](plots/serve_distribution.png)

**Honest takeaways:**
- Both adaptive/mixed curricula (teacher, random) dramatically outperform
  training on a single fixed difficulty. Fixed-hard barely learns anything —
  with sparse successes early on, there's little reward signal to learn from.
  Fixed-easy converges quickly but plateaus low and generalizes poorly to
  harder test mazes.
- The teacher outperforms random curriculum on every metric here, and its
  serving distribution confirms it shifts extra practice toward harder
  levels (L2, L4) rather than staying uniform.
- The margin between teacher and random is real but not huge at this episode
  budget — with only 3,000 episodes and a single random seed, this should be
  read as a promising trend, not a statistically bulletproof result. A
  natural extension (see below) is multi-seed evaluation and a longer budget
  to see whether the gap widens.

## Project structure

```
gridworld.py      # maze generation + environment
neural_net.py     # from-scratch MLP (forward/backward/Adam)
dqn_agent.py       # DQN student: replay buffer, target network, epsilon-greedy
teacher.py         # LearningProgressTeacher (UCB1 bandit) + baselines
train.py           # runs all 4 conditions, saves results/results.json
plot_results.py    # generates plots/*.png from results.json
```

## Running it

```bash
pip install numpy matplotlib
python train.py          # ~2-3 minutes on CPU, no GPU needed
python plot_results.py
```

## Possible extensions

- Replace the discrete 5-level bandit with a continuous parameter space
  (à la ALP-GMM) so the teacher can propose arbitrary difficulty values.
- Multi-seed runs with confidence intervals for a more rigorous comparison.
- Swap the grid-world for a harder domain (e.g. procedurally generated
  platformer levels) to see if the teacher's advantage grows with task
  complexity.