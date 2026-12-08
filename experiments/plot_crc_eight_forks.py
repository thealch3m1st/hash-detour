"""Plot two observed forks and the exact horizon visible to the shorter policy."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--twelve',action='store_true')
args=parser.parse_args()
if args.twelve:
    matched=json.loads((root/'results/crc_twelve_ahead.json').read_text())
    items=[]
    for seed,idx,h in ((19725,936,10),(19666,5742,11)):
        batch=next(b for b in matched['batches'] if b['primary_rng_seed']==seed)
        items.append((next(r for r in batch['examples'] if r['stream']==idx),h))
    filename='crc_twelve_forks.png'
else:
    screen=json.loads((root/'results/crc_record_screen.json').read_text())
    matched=json.loads((root/'results/crc_eight_ahead.json').read_text())
    seven=next(r for r in screen['records'] if r['batch_seed']==900953 and r['screen_index']==11053)
    batch=next(b for b in matched['batches'] if b['primary_rng_seed']==19868)
    eight=next(r for r in batch['examples'] if r['stream']==1371)
    items=[(seven,6),(eight,7)]
    filename='crc_eight_forks.png'
fig,axes=plt.subplots(2,1,figsize=(9.4,4.9),layout='constrained')
for ax,(r,h) in zip(axes,items):
    decision=next(d for d in r['decisions'] if d['policies']==[h,h+1])
    t=decision['write']
    ax.set_title(f"Write {t}   ·   CRC 0x{decision['crc'].upper()}",loc='left',weight='bold')
    ax.axvspan(t,t+h,color='#e8edf2')
    ax.axvline(t+h,ls=':',color='#66727b')
    for y,k,word,color in zip((1,0),(h,h+1),decision['chosen'],('#956329','#087b77')):
        item=next(v for v in r['replays'] if v['lookahead']==k)
        end=item['length']
        ax.plot([t,end],[y,y],lw=4,color=color,marker='o')
        ax.annotate(f"{end} writes  ·  {item['side_bits']} side bits",(end,y),
                    xytext=(8,0),textcoords='offset points',va='center',color=color)
    ax.set_yticks([1,0],[f"{k} ahead   0x{w.upper()}" for k,w in zip((h,h+1),decision['chosen'])])
    ax.set_xlim(t-1,r['stop']['writes']+max(10,(r['stop']['writes']-t)*.32))
    ax.set_ylim(-.55,1.55)
    ax.spines[['left','right','top']].set_visible(False)
    ax.tick_params(axis='y',length=0)
axes[1].set_xlabel('Write number  ·  shading marks the shorter lookahead window')
fig.savefig(root/'figures'/filename,dpi=160)
