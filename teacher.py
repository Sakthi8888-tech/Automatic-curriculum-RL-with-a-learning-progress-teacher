"""
teacher.py

The "teacher": a UCB1 multi-armed bandit whose arms are difficulty
levels. Instead of maximizing raw success rate, the teacher is
rewarded by the student's *learning progress* -- the absolute change
in success rate on a difficulty level between recent windows.

This is the core idea behind automatic curriculum learning
(cf. Matiisen et al. 2017, "Teacher-Student Curriculum Learning";
Portelas et al. 2020, ALP-GMM): serve tasks where the student is
improving fastest, rather than tasks that are uniformly hard or easy.
"""

import numpy as np
from collections import deque


class LearningProgressTeacher:
    def __init__(self, n_levels, window=20, ucb_c=0.15, seed=0):
        self.n_levels = n_levels
        self.window = window
        self.ucb_c = ucb_c
        self.rng = np.random.default_rng(seed)

        self.counts = np.zeros(n_levels)
        self.value_estimate = np.zeros(n_levels)  # running avg learning-progress reward
        self.recent_success = [deque(maxlen=window) for _ in range(n_levels)]
        self.total_picks = 0

    def _success_rate(self, level):
        hist = self.recent_success[level]
        if len(hist) == 0:
            return 0.0
        return float(np.mean(hist))

    def select_level(self):
        self.total_picks += 1
        # play each arm once first
        unplayed = np.where(self.counts == 0)[0]
        if len(unplayed) > 0:
            return int(unplayed[0])

        ucb = self.value_estimate + self.ucb_c * np.sqrt(
            np.log(self.total_picks) / self.counts
        )
        return int(np.argmax(ucb))

    def update(self, level, success):
        prev_rate = self._success_rate(level)
        self.recent_success[level].append(1.0 if success else 0.0)
        new_rate = self._success_rate(level)

        learning_progress = abs(new_rate - prev_rate)  # absolute learning progress (ALP)

        self.counts[level] += 1
        n = self.counts[level]
        # incremental mean update of the bandit's value estimate
        self.value_estimate[level] += (learning_progress - self.value_estimate[level]) / n


class RandomTeacher:
    """Baseline: pick a difficulty level uniformly at random."""

    def __init__(self, n_levels, seed=0):
        self.n_levels = n_levels
        self.rng = np.random.default_rng(seed)

    def select_level(self):
        return int(self.rng.integers(0, self.n_levels))

    def update(self, level, success):
        pass


class FixedTeacher:
    """Baseline: always serve a single fixed difficulty level."""

    def __init__(self, level):
        self.level = level

    def select_level(self):
        return self.level

    def update(self, level, success):
        pass