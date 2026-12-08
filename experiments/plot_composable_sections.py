"""Plot state storage as circuit sections join, break symmetry or uncompute."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


root=Path(__file__).resolve().parents[1]
data=json.loads((root/'results/composable_sections_24.json').read_text())
rows={r['name']:r for r in data['records'] if r['seed']==67329}
fig,axes=plt.subplots(1,2,figsize=(10.8,4.5),layout='constrained',sharey=True)
settings=[
    ('When components join',[
        ('joining MaxCut','Rings joined by bridges','#087b77','o'),
        ('noncommuting bridge','Noncommuting bridge','#995928','s'),
        ('commuting bridge','Commuting bridge','#535593','^')]),
    ('When a section is reversed',[
        ('perturbed echo','Changed inverse angle','#995928','s'),
        ('verified echo','Exact inverse','#087b77','o')])]
for ax,(title,series) in zip(axes,settings):
    for i,(name,label,color,marker) in enumerate(series):
        y=rows[name]['methods']['composed']['persistent_amplitudes']
        ax.plot(range(1,1+len(y)),y,label=label,lw=2.4,marker=marker,color=color,
                ls='--' if i==0 and title.startswith('When a section') else '-')
    ax.axhline(2**24,color='#777777',lw=1,ls=':')
    ax.text(1.02,2**24,'dense 24-qubit state',color='#666666',va='bottom',fontsize=9)
    ax.set_title(title,loc='left',weight='bold')
    ax.set_xlabel('Circuit section')
    ax.set_xticks(range(1,len(y)+1))
    ax.set_yscale('log',base=2)
    ax.set_ylim(64,2**26)
    ax.set_yticks([128,1024,8192,65536,2**20,2**24])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos: f'{int(v):,}'))
    ax.grid(axis='y',alpha=.15)
    ax.legend(loc='center left',fontsize=9,frameon=False)
    ax.spines[['top','right']].set_visible(False)
axes[0].set_ylabel('Amplitudes used during the section')
fig.savefig(root/'figures/composable_sections.png',dpi=160)
