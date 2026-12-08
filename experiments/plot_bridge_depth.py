"""Show where increasing depth costs time and where adding pairs costs memory."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
def load(name):
    return json.loads((root/"results"/(name+".json")).read_text())

test = load("bridge_depth_selection")["test"]
live = load("bridge_deep_dispatch") + load("bridge_depth_limits")[2:]
fig,(time_ax,mem_ax) = plt.subplots(1,2,figsize=(11,4.6),layout="constrained")
for seed,color,marker in [(7927,"#00796b","o"),(8011,"#6653a0","s")]:
    rows = [r for r in live if r["job"][0]==34 and r["job"][2:4]==["loop8",seed]]
    ok = [r for r in rows if r["run"]["status"]=="ok"]
    time_ax.plot([r["job"][1] for r in ok],[r["run"]["worker_wall_s"] for r in ok],
                 marker=marker,color=color,label=f"Seed {seed}",alpha=.85)
    for r in rows:
        if r["run"]["status"]=="deadline":
            time_ax.scatter(r["job"][1],10,color=color,marker="x",s=65)
time_ax.axhline(10,color="#888",lw=1,ls="--")
time_ax.text(34,10.6,"10-second deadline",color="#444",fontsize=9)
ticks=[32,64,128,256,512,1024]
time_ax.set(xscale="log",yscale="log",xlabel="Bridges requested",ylabel="End-to-end wall time (s)",
            title="Revisiting eight neighboring pairs")
time_ax.set_xticks(ticks,labels=[str(t) for t in ticks])
time_ax.set_yticks([1,2,5,10],labels=["1","2","5","10"])
time_ax.set_ylim(.5,14)
time_ax.legend(frameon=False,loc="lower right")
for pattern,color,marker,label in [("fresh","#aa522d","^","Randomly located"),("neighbor","#00796b","o","Neighboring")]:
    for d in sorted({r["job"][1] for r in test if r["job"][0]==34 and r["job"][2]==pattern}):
        rows=[r for r in test if r["job"][:3]==[34,d,pattern]]
        vals=[r["methods"][r["selected"]["state"]]["peak_mib"] for r in rows
              if r["methods"][r["selected"]["state"]]["status"]=="ok"]
        if vals:
            mem_ax.scatter([d]*len(vals),vals,marker=marker,color=color,s=52,alpha=.75)
        if len(vals)<len(rows):
            mem_ax.text(d,max(vals,default=600)+30,f"{len(vals)}/{len(rows)} finished",
                        ha="center",color=color,fontsize=9)
    mem_ax.scatter([],[],color=color,marker=marker,label=label)
mem_ax.axhline(768,color="#888",lw=1,ls="--")
mem_ax.text(7,778,"768 MiB limit",fontsize=9,color="#444")
mem_ax.set(xlabel="Fresh pairs, one bridge each",ylabel="Peak worker memory (MiB)",
           title="Adding new pairs",xticks=[7,8,9,10],ylim=(0,850),xlim=(6.65,10.4))
mem_ax.legend(frameon=False)
for ax in (time_ax,mem_ax):
    ax.grid(axis="y",alpha=.18)
    ax.spines[["top","right"]].set_visible(False)
fig.suptitle("34-qubit reusable states on one CPU",weight="bold")
fig.savefig(root/"figures/bridge_depth_limits.png",dpi=160)
