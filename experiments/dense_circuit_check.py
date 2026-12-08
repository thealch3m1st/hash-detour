"""Evaluate the same controlled mixers in the full bitstring and feasible bases."""
import json
from statistics import median

import numpy as np

from bench_wide_hybrid import basis, cpu_reference


def compare(groups=4,width=4,depth=512):
    n=groups*width
    keys,values,pairs,weights,tables,_=basis(groups,width,.77,681)
    labels=np.arange(1<<n,dtype=np.int32)
    scores=np.zeros(len(labels),np.int16)
    dense_pairs=[]
    for q in range(n):
        g,d=divmod(q,width)
        blockers=1<<q
        for v in range(n):
            h,e=divmod(v,width)
            if (g==h or (g<h and not tables[g,h][d+1,e+1])
                    or (h<g and not tables[h,g][e+1,d+1])):
                blockers |= 1<<v
        left=labels[(labels&blockers)==0]
        dense_pairs.append((left,left^(1<<q)))
        scores+=(((labels>>q)&1)*weights[g,d+1]).astype(np.int16)
    embedded=np.zeros_like(keys)
    for g in range(groups):
        digit=keys//(width+1)**g%(width+1)
        occupied=digit!=0
        embedded[occupied]|=1<<(width*g+digit[occupied]-1)
    assert np.array_equal(scores[embedded],values)
    layers=[(1+3*i//depth,8-7*i//(depth-1)) for i in range(depth)]
    times={'dense':[],'feasible':[]}
    for rep in range(4):
        for mode in (('dense','feasible') if rep%2==0 else ('feasible','dense')):
            if mode=='dense':
                dense,sec=cpu_reference(scores,dense_pairs,layers)
            else:
                reduced,sec=cpu_reference(values,pairs,layers)
            if rep: times[mode].append(sec)
    lifted=np.zeros_like(dense)
    lifted[embedded]=reduced
    error=float(abs(lifted-dense).max())
    assert error<1e-12 and abs(np.vdot(dense,dense)-1)<1e-10
    return dict(qubits=n,depth=depth,dense_states=len(labels),feasible_states=len(keys),
                max_amplitude_error=error,seconds=times,median_seconds={k:median(v) for k,v in times.items()})


if __name__=='__main__':
    print(json.dumps(compare(),indent=2))
