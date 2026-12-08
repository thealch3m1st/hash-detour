"""Plot the fraction of primary streams that continue delivering validated writes."""
import json
from pathlib import Path
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

root=Path(__file__).resolve().parents[1]
data=json.loads((root/'results/streaming_side_bits.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(11.1,4.6))
fig.subplots_adjust(left=.075,right=.985,top=.72,bottom=.18,wspace=.20)
paper='#faf7f0'
fig.patch.set_facecolor(paper)
fig.text(.065,.93,'How long can both streams keep writing?',size=21,color='#1c3941',weight='bold')
fig.text(.067,.835,'8,192 trials per workload   ·   online decoding   ·   8 flips per write   ·   16 ones per register',color='#465f67')
for ax,name,title in zip(axes,('walk','crc'),('±1 walk','CRC-16')):
    ax.set_facecolor(paper)
    for r,color,marker in zip(data['workloads'][name],('#949599','#3b6493','#008374'),('s','^','o')):
        xs=[s['writes'] for s in r['rows']]
        ys=[s['reach']/data['streams'] for s in r['rows']]
        ax.plot(xs,ys,color=color,marker=marker,lw=2.2,ms=5,label=f'{r["lookahead"]} ahead')
    ax.set_xscale('log',base=2)
    ax.set_xticks(xs,list(map(str,xs)))
    ax.set_xlabel('Consecutive writes')
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.set_title(title,loc='left',size=14,weight='bold',color='#1c3941')
    ax.spines[['right','top']].set_visible(False)
    ax.grid(axis='y',alpha=.18)
axes[0].set_ylabel('Streams reaching this length')
axes[0].set_ylim(.92,1.005)
axes[1].set_ylim(-.025,.75)
axes[1].legend(frameon=False)
fig.savefig(root/'figures/streaming_side_bits.png',dpi=155,facecolor=paper)
