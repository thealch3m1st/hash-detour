"""Plot measured side capacity and frame feasibility from the paired workload sweep."""
import json
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

root = Path(__file__).resolve().parents[1]
data = json.loads((root/'results/trace_messages.json').read_text())
fig, (reach, rate) = plt.subplots(1, 2, figsize=(11, 4.45))
fig.patch.set_facecolor('#faf7f0')
fig.subplots_adjust(left=.085, right=.98, top=.76, bottom=.24, wspace=.30)
fig.text(.065,.925,'How much can the edit choices carry?',fontsize=21,weight='bold',color='#203944')
fig.text(.067,.84,'8,192 primary streams per workload   ·   16 ones per word   ·   exactly 8 bits flip per write',color='#435b66')
for name, color, label in [('walk','#087f78','±1 walk'), ('crc','#b35234','CRC-16')]:
    rows=data['workloads'][name]['rows']
    x=[r['writes'] for r in rows]
    reach.plot(x,[r['feasible']/r['streams'] for r in rows],'o-',lw=2.2,color=color,label=label)
    valid=[r for r in rows if r['feasible']]
    rate.plot([r['writes'] for r in valid],[r['bits_per_write_when_feasible'] for r in valid],'o-',lw=2.2,color=color)
    rate.plot(x,[r['bits_per_requested_write_including_failures'] for r in rows],':',lw=2.6,color=color)
for ax in reach,rate:
    ax.set_facecolor('#faf7f0')
    ax.set_xscale('log',base=2)
    ax.set_xticks(x,[str(k) for k in x])
    ax.set_xlabel('Writes per frame')
    ax.grid(axis='y',alpha=.19)
    ax.spines[['right','top']].set_visible(False)
reach.set_title('Can the primary frame be encoded?',loc='left',fontsize=13,weight='bold')
reach.set_ylim(-.04,1.06)
reach.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
reach.legend(frameon=False)
rate.set_title('Recoverable side bits per write',loc='left',fontsize=13,weight='bold')
rate.set_ylim(-.3,9.1)
fig.text(.57,.08,'Solid: feasible frames     Dotted: all requested frames',fontsize=9,color='#435b66')
fig.savefig(root/'figures/trace_messages.png',dpi=160,facecolor=fig.get_facecolor())
