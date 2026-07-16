"""
plot_results.py

Generates the two headline figures for the README:
  1. Test success rate vs training episodes, for all 4 conditions
  2. Final difficulty-serving distribution of each teacher/strategy
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {
    "teacher": "Learning-Progress Teacher (ours)",
    "random": "Random curriculum",
    "fixed_easy": "Fixed: easy only",
    "fixed_hard": "Fixed: hard only",
}
COLORS = {
    "teacher": "#1f77b4",
    "random": "#7f7f7f",
    "fixed_easy": "#2ca02c",
    "fixed_hard": "#d62728",
}


def smooth(values, window=3):
    values = np.array(values)
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def main():
    with open("results/results.json") as f:
        results = json.load(f)

    # --- Figure 1: learning curves ---
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, data in results.items():
        eps = [h["episode"] for h in data["history"]]
        rates = [h["success_rate"] for h in data["history"]]
        smoothed = smooth(rates, window=3)
        eps_s = eps[len(eps) - len(smoothed):]
        ax.plot(eps_s, smoothed, label=LABELS[name], color=COLORS[name], linewidth=2)

    ax.set_xlabel("Training episodes")
    ax.set_ylabel("Held-out test success rate")
    ax.set_title("Student performance under different curriculum strategies")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig("plots/learning_curves.png", dpi=150)
    print("Saved plots/learning_curves.png")

    # --- Figure 2: difficulty serving distribution ---
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    n_levels = len(next(iter(results.values()))["difficulty_serve_distribution"])
    x = np.arange(n_levels)
    width = 0.2
    for i, (name, data) in enumerate(results.items()):
        dist = data["difficulty_serve_distribution"]
        ax2.bar(x + (i - 1.5) * width, dist, width, label=LABELS[name], color=COLORS[name])

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"L{i}\n(density {d})" for i, d in enumerate([0.05, 0.15, 0.25, 0.35, 0.45])])
    ax2.set_ylabel("Fraction of episodes served at this difficulty")
    ax2.set_title("Which difficulty levels did each strategy actually train on?")
    ax2.legend(frameon=False)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    fig2.tight_layout()
    fig2.savefig("plots/serve_distribution.png", dpi=150)
    print("Saved plots/serve_distribution.png")


if __name__ == "__main__":
    main()