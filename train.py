"""
train.py

Runs the FlowRL experiment: trains a DQN student under four different
task-selection strategies and evaluates each on a fixed, held-out test
set of mazes spanning all difficulty levels.

Conditions:
    teacher   - LearningProgressTeacher (UCB1 bandit on learning progress)
    random    - uniform random difficulty selection
    fixed_easy  - always the easiest level
    fixed_hard  - always the hardest level

Usage:
    python train.py
"""

import json
import numpy as np

from gridworld import GridWorldEnv, MazePool
from dqn_agent import DQNAgent
from teacher import LearningProgressTeacher, RandomTeacher, FixedTeacher

SIZE = 6
MAX_STEPS = 40
DENSITIES = [0.05, 0.15, 0.25, 0.35, 0.45]
POOL_SIZE = 40
TEST_MAZES_PER_LEVEL = 15

TOTAL_EPISODES = 3000
EVAL_EVERY = 50
SEED = 42


def build_pools(seed_offset):
    return [MazePool(SIZE, d, POOL_SIZE, seed=1000 + seed_offset + i) for i, d in enumerate(DENSITIES)]


def build_test_set(seed=999):
    """A fixed held-out test set, shared across all conditions for fair comparison."""
    rng = np.random.default_rng(seed)
    test_set = []
    for level, d in enumerate(DENSITIES):
        pool = MazePool(SIZE, d, TEST_MAZES_PER_LEVEL, seed=5000 + level)
        for maze in pool.mazes:
            test_set.append((level, maze))
    return test_set


def evaluate(agent, env, test_set):
    successes = []
    per_level = {i: [] for i in range(len(DENSITIES))}
    for level, maze in test_set:
        s = env.reset(maze)
        done = False
        while not done:
            a = agent.act(s, greedy=True)
            s, r, done, info = env.step(a)
        successes.append(1.0 if info["success"] else 0.0)
        per_level[level].append(1.0 if info["success"] else 0.0)
    overall = float(np.mean(successes))
    per_level_rate = {i: float(np.mean(v)) for i, v in per_level.items()}
    return overall, per_level_rate


def run_condition(name, teacher_factory, seed=SEED):
    print(f"\n=== Running condition: {name} ===")
    env = GridWorldEnv(size=SIZE, max_steps=MAX_STEPS)
    agent = DQNAgent(env.state_dim, env.n_actions, seed=seed)
    pools = build_pools(seed_offset=seed)
    teacher = teacher_factory()
    test_set = build_test_set()
    rng = np.random.default_rng(seed + 777)

    history = []  # list of (episode, overall_success_rate, per_level dict)
    level_serve_counts = np.zeros(len(DENSITIES))

    for ep in range(1, TOTAL_EPISODES + 1):
        level = teacher.select_level()
        level_serve_counts[level] += 1
        maze = pools[level].sample(rng)

        s = env.reset(maze)
        done = False
        ep_success = False
        while not done:
            a = agent.act(s)
            s2, r, done, info = env.step(a)
            agent.store(s, a, r, s2, float(done))
            agent.train_step()
            s = s2
        ep_success = info["success"]
        teacher.update(level, ep_success)

        if ep % EVAL_EVERY == 0:
            overall, per_level_rate = evaluate(agent, env, test_set)
            history.append({"episode": ep, "success_rate": overall, "per_level": per_level_rate})
            print(f"  ep {ep:5d} | test success rate: {overall:.3f} | eps: {agent.epsilon():.3f}")

    serve_dist = (level_serve_counts / level_serve_counts.sum()).tolist()
    return {"name": name, "history": history, "difficulty_serve_distribution": serve_dist}


def main():
    conditions = {
        "teacher": lambda: LearningProgressTeacher(len(DENSITIES), seed=SEED),
        "random": lambda: RandomTeacher(len(DENSITIES), seed=SEED),
        "fixed_easy": lambda: FixedTeacher(0),
        "fixed_hard": lambda: FixedTeacher(len(DENSITIES) - 1),
    }

    all_results = {}
    for name, factory in conditions.items():
        result = run_condition(name, factory)
        all_results[name] = result

    with open("results/results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("\nSaved results to results/results.json")


if __name__ == "__main__":
    main()