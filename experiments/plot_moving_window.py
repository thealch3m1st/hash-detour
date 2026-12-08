"""Plot measured resident state growth and the furthest timed checkpoints."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
def read(stem):
    return json.loads((root/"results"/f"{stem}.json").read_text())

rows = read("moving_bridge_window") + read("moving_bridge_controls") + read("moving_bridge_wide")
fig,(state,time) = plt.subplots(1,2,figsize=(10.6,4.4),layout="constrained")
for mode,label,color,style in [
        ("scan","Moving · ordered","#00766e","-"),
        ("fixed_scan","Fixed · ordered","#7553a1","--"),
        ("shuffle","Moving · shuffled","#b45929","-")]:
    matches=[r for r in rows if r["job"][:4]==[34,8,1,mode]]
    for i,row in enumerate(matches):
        coords=[t for t in row["run"]["trace"] if t["bridge"]%8==0]
        state.plot([t["bridge"] for t in coords],[t["state_bytes"]/2**20 for t in coords],
                   style,color=color,marker=".",label=label if i==0 else None,alpha=1 if i==0 else .55)
        if mode=="shuffle":
            state.plot(coords[-1]["bridge"],coords[-1]["state_bytes"]/2**20,"x",color=color,ms=8)
state.set(title="34 qubits · eight bridges per window",xlabel="Bridges completed",
          ylabel="Stored state tensors (MiB)",yscale="log",xticks=[8,16,32,48,64,80])
state.set_yticks([.5,1,2,4,8,16,32],labels=["0.5","1","2","4","8","16","32"])
state.legend(frameon=False,fontsize=9)
for stride,label,color in [(1,"Move one pair","#00766e"),(4,"Move up to four pairs","#3479ac")]:
    matches=[r for r in rows if r["job"][0]>=34 and r["job"][2:4]==[stride,"scan"]]
    for seed in (9037,9581):
        group=sorted((r for r in matches if r["job"][4]==seed),key=lambda r:r["job"][0])
        ok=[r for r in group if r["run"]["status"]=="ok"]
        time.plot([r["job"][0] for r in ok],[r["run"]["wall_s"] for r in ok],marker="o",color=color,
                  label=label if seed==9037 else None,alpha=1 if seed==9037 else .55)
        for r in group:
            if r["run"]["status"]!="ok":
                time.plot(r["job"][0],10,"x",color=color)
time.axhline(10,ls=":",color="#777")
time.text(34,10.6,"10-second limit",fontsize=9,color="#555")
time.set(title="Ordered sweeps across both rings",xlabel="Total qubits",
         ylabel="End-to-end time (s)",yscale="log",xticks=[34,50,66],ylim=(.12,14))
time.set_yticks([.2,.5,1,2,5,10],labels=["0.2","0.5","1","2","5","10"])
time.legend(frameon=False,fontsize=9)
for ax in (state,time):
    ax.grid(axis="y",alpha=.18)
    ax.spines[["top","right"]].set_visible(False)
fig.savefig(root/"figures/moving_bridge_window.png",dpi=165)
