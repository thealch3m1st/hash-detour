"""Plot measured process memory and simulation time for the two widest circuits."""
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root = Path(__file__).resolve().parents[1]
def load(name):
    return json.loads((root / "results" / (name+".json")).read_text())

standard = load("budgeted_bridge_scaling")
tiled = load("tiled_bridge_scaling")
endpoint = load("bridge_endpoint_reference")
seeds = [str(s) for s in standard["held_seeds"]]
styles = {"eager": ("#4263a3", "o", "Compress every bridge"),
          "defer8": ("#bc7125", "^", "Wait for 8 terms"),
          "defer32": ("#905186", "s", "Wait for 32 terms"),
          "tiled": ("#007d75", "D", "Compress in row tiles"),
          "endpoint": ("#ad3d4e", "*", "Exact endpoint only")}
fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
for i, family in enumerate(("repeated", "spreading")):
    for j, n in enumerate((32, 34)):
        ax = axes[i,j]
        row = next(r for r in standard["results"] if (r["qubits"],r["family"]) == (n,family))
        cases = {p:[row["held"][s][p] for s in seeds] for p in ("eager", "defer8", "defer32")}
        extra = next(r for r in tiled["results"] if (r["qubits"],r["family"]) == (n,family))
        cases["tiled"] = [extra["cases"][s] for s in seeds]
        reference = next(r for r in endpoint["results"] if (r["qubits"],r["family"]) == (n,family))
        cases["endpoint"] = [reference["cases"][s] for s in seeds]
        for policy, records in cases.items():
            color, marker, label = styles[policy]
            ok = [r for r in records if r["status"] == "ok"]
            if ok:
                ax.scatter([r["peak_mib"] for r in ok], [r["seconds"] for r in ok],
                           color=color, marker=marker, alpha=.35, s=34)
                ax.scatter(median(r["peak_mib"] for r in ok), median(r["seconds"] for r in ok),
                           facecolors="none", edgecolors=color, marker=marker, s=100)
        ax.set(xscale="log", yscale="log", title=f"{n} qubits · {family} pairs")
        ax.set_xticks([40, 80, 160, 320, 640], labels=["40","80","160","320","640"])
        ax.set_yticks([.05, .1, .25, .5, 1, 2], labels=["0.05","0.1","0.25","0.5","1","2"])
        ax.grid(alpha=.18, which="both")
        ax.spines[["top","right"]].set_visible(False)
        if i == 1:
            ax.set_xlabel("Peak worker memory (MiB)")
        if j == 0:
            ax.set_ylabel("Simulation and readout (seconds)")
fig.legend(handles=[Line2D([],[],ls="",color=c,marker=m,label=label)
                    for c,m,label in styles.values()], loc="lower center", ncol=3, frameon=False)
fig.suptitle("Speed and memory for completed runs", weight="bold", size=15)
fig.tight_layout(rect=(0,.11,1,.97))
fig.savefig(root / "figures/bridge_resource_tradeoff.png", dpi=160)
