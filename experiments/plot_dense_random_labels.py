"""Plot exact bounds on recoverable streak length in the dense-circuit stress test."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


root=Path(__file__).resolve().parents[1]
record=json.loads((root/'results/dense_random_30_labels.json').read_text())
fig,ax=plt.subplots(figsize=(8.5,4.6),layout='constrained')
for key,title,color,ls in [('gate_partners','Gate destinations','#087b77','-'),
                          ('measurements','Circuit measurements','#b65724','-'),
                          ('uniform_control','Uniform random labels','#444b65','--')]:
    values=np.asarray(record[key]['max_possible_reach'])
    x=np.arange(1,len(values))
    valid=values[1:]>0
    ax.step(x[valid],100*values[1:][valid]/values[0],where='post',color=color,lw=2,ls=ls,label=title)
    ax.plot(x[valid][-1],100*values[1:][valid][-1]/values[0],'o',color=color,ms=4)
ax.set_title('How far can each 30-bit label stream go?',loc='left',weight='bold',fontsize=17)
ax.set_xscale('log',base=2)
ax.set_yscale('log')
ax.set_xticks([1,2,4,8,16,32,64,128],labels=['1','2','4','8','16','32','64','128'])
ax.set_yticks([.01,.1,1,10,100],labels=['0.01%','0.1%','1%','10%','100%'])
ax.set_xlabel('Consecutive labels, starting at the first write')
ax.set_ylabel('Traces with any legal encoding')
ax.grid(visible=True,which='major',alpha=.2)
ax.legend(frameon=False)
ax.spines[['right','top']].set_visible(False)
fig.savefig(root/'figures/dense_random_30_labels.png',dpi=160)
