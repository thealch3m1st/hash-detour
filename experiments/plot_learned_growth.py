"""Compare the largest individual saving with the full held-out population."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
data = json.loads((root / "results/learned_rank_evolution.json").read_text())
example = data["most_saved_example"]
fig, (trace, summary) = plt.subplots(1, 2, figsize=(11.5, 4.3), layout="constrained")
series = [
    ("even", "Even budget", "#64748b"),
    ("trained constant", "Fixed late budget", "#aa5b20"),
    ("learned", "Learned choice", "#007d78"),
    ("local oracle", "Try all nine", "#7262a5"),
]
for key, label, color in series[:3]:
    trace.plot(range(1, 9), example["policies"][key]["ranks"], marker="o",
               label=label, color=color, lw=2)
trace.axvline(4.5, ls=":", color="#777", lw=1)
trace.set(title="Largest learned saving over an even budget",
          xlabel="Bridge between the two rings", ylabel="Retained terms", xticks=range(1, 9))
trace.legend(frameon=False)
for i, (key, label, color) in enumerate(series):
    value = data["results"][key]["mean_rank"]
    summary.scatter(value, i, color=color, s=70)
    summary.text(value + .026, i, f"{value:.3f}", va="center", color=color)
summary.set(yticks=range(4), yticklabels=[row[1] for row in series],
            xlim=(8.25, 9.02), ylim=(3.6, -.6), xlabel="Mean retained terms per bridge",
            title="All 144 held-out runs")
for ax, grid_axis in ((trace, "y"), (summary, "x")):
    ax.grid(axis=grid_axis, alpha=.18)
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig(root / "figures/learned_bridge_growth.png", dpi=160)
