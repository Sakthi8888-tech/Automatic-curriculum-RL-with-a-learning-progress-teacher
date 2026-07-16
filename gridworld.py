"""
gridworld.py

A minimal, dependency-free grid-navigation environment used as the
"student" task in the FlowRL curriculum-learning experiment.

Each maze is an NxN grid with:
  - a fixed start cell (top-left)
  - a fixed goal cell (bottom-right)
  - randomly placed wall cells, whose density controls difficulty

Mazes are guaranteed solvable (checked via BFS) at generation time.
A pool of mazes is pre-generated for each difficulty level so that
every episode presents a *new* maze instance, forcing the student
agent to learn a generalizable policy rather than memorize one layout.
"""

from collections import deque
import numpy as np


ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right
ACTION_NAMES = ["UP", "DOWN", "LEFT", "RIGHT"]


def _is_solvable(walls, size, start, goal):
    """BFS reachability check."""
    q = deque([start])
    seen = {start}
    while q:
        r, c = q.popleft()
        if (r, c) == goal:
            return True
        for dr, dc in ACTIONS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < size and 0 <= nc < size and (nr, nc) not in seen:
                if not walls[nr, nc]:
                    seen.add((nr, nc))
                    q.append((nr, nc))
    return False


def generate_maze(size, obstacle_density, rng):
    """Generate a single solvable maze as a boolean wall grid."""
    start, goal = (0, 0), (size - 1, size - 1)
    while True:
        walls = rng.random((size, size)) < obstacle_density
        walls[start] = False
        walls[goal] = False
        if _is_solvable(walls, size, start, goal):
            return walls


class MazePool:
    """Pre-generates and caches a pool of mazes for a given difficulty."""

    def __init__(self, size, obstacle_density, pool_size, seed):
        rng = np.random.default_rng(seed)
        self.size = size
        self.obstacle_density = obstacle_density
        self.mazes = [generate_maze(size, obstacle_density, rng) for _ in range(pool_size)]

    def sample(self, rng):
        idx = rng.integers(0, len(self.mazes))
        return self.mazes[idx]


class GridWorldEnv:
    """
    Episodic navigation task.

    State representation returned to the agent is a flat float vector:
        [wall_grid.flatten(), agent_onehot, goal_onehot]
    length = 3 * size * size

    This lets a single function-approximator generalize across the
    many different maze layouts within (and across) difficulty levels.
    """

    def __init__(self, size=6, max_steps=40):
        self.size = size
        self.max_steps = max_steps
        self.state_dim = 3 * size * size
        self.n_actions = 4
        self.start = (0, 0)
        self.goal = (size - 1, size - 1)
        self._walls = None
        self._pos = None
        self._steps = 0

    def reset(self, walls):
        self._walls = walls
        self._pos = self.start
        self._steps = 0
        return self._encode()

    def _encode(self):
        size = self.size
        wall_flat = self._walls.astype(np.float32).flatten()
        agent_oh = np.zeros((size, size), dtype=np.float32)
        agent_oh[self._pos] = 1.0
        goal_oh = np.zeros((size, size), dtype=np.float32)
        goal_oh[self.goal] = 1.0
        return np.concatenate([wall_flat, agent_oh.flatten(), goal_oh.flatten()])

    def step(self, action):
        dr, dc = ACTIONS[action]
        r, c = self._pos
        nr, nc = r + dr, c + dc
        self._steps += 1

        moved = False
        if 0 <= nr < self.size and 0 <= nc < self.size and not self._walls[nr, nc]:
            self._pos = (nr, nc)
            moved = True

        done = False
        reward = -0.02  # small step penalty encourages short paths
        if not moved:
            reward -= 0.05  # bump penalty
        if self._pos == self.goal:
            reward = 1.0
            done = True
        elif self._steps >= self.max_steps:
            done = True

        return self._encode(), reward, done, {"success": self._pos == self.goal}