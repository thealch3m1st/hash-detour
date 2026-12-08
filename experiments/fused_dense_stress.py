"""Exact gate fusion and a device-specific, timing-trained kernel selector."""
import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np
import torch
import triton
import triton.language as tl

from dense_random_stress import _gate, _stats, cpu_reference, gates


@triton.jit
def _rotate(x,y,u,v,a,b,c,d):
    x=x.to(tl.float32)
    y=y.to(tl.float32)
    u=u.to(tl.float32)
    v=v.to(tl.float32)
    return (a*x-b*y+c*u-d*v, a*y+b*x+c*v+d*u,
            -c*x-d*y+a*u+b*v, -c*y+d*x+a*v-b*u)


@triton.jit
def _pair(state,bit1,bit2,a,b,c,d,e,f,g,h,B:tl.constexpr):
    raw=tl.program_id(0).to(tl.int64)*B+tl.arange(0,B)
    m=tl.cast(bit1,tl.int64)
    n=tl.cast(bit2,tl.int64)
    small=tl.minimum(m,n)
    large=tl.maximum(m,n)
    i=(raw & (small-1)) | ((raw & ~(small-1))<<1)
    i=(i & (large-1)) | ((i & ~(large-1))<<1)
    j=i|m
    k=i|n
    l=j|n
    x0,y0,x1,y1=_rotate(tl.load(state+2*i),tl.load(state+2*i+1),
                         tl.load(state+2*j),tl.load(state+2*j+1),a,b,c,d)
    x2,y2,x3,y3=_rotate(tl.load(state+2*k),tl.load(state+2*k+1),
                         tl.load(state+2*l),tl.load(state+2*l+1),a,b,c,d)
    r0,s0,r2,s2=_rotate(x0,y0,x2,y2,e,f,g,h)
    r1,s1,r3,s3=_rotate(x1,y1,x3,y3,e,f,g,h)
    tl.store(state+2*i,r0)
    tl.store(state+2*i+1,s0)
    tl.store(state+2*j,r1)
    tl.store(state+2*j+1,s1)
    tl.store(state+2*k,r2)
    tl.store(state+2*k+1,s2)
    tl.store(state+2*l,-r3)
    tl.store(state+2*l+1,-s3)


def group(circuit):
    groups=[]
    i=0
    while i<len(circuit):
        a=circuit[i]
        assert a[1]==-1
        if i+1<len(circuit) and circuit[i+1][1]==a[0]:
            groups.append((a,circuit[i+1]))
            i+=2
        else:
            groups.append((a,))
            i+=1
    return groups


def launch(state,ops,block):
    if not block or len(ops)==1:
        for q,p,*v in ops:
            _gate[(len(state)//512,)](state,1<<q,1<<p if p>=0 else 0,*v,False,256)
    else:
        (q,_,*u),(p,_,*v)=ops
        _pair[(len(state)//(4*block),)](state,1<<q,1<<p,*u,*v,block)


def bucket(ops):
    # Coalescing depends on how many contiguous amplitudes precede the first gap.
    return min(ops[0][0],ops[1][0],8)//2


def reset(state):
    state[:,0].fill_(len(state)**-.5)
    state[:,1].zero_()


def train(state,n):
    start=perf_counter()
    pilots=group(gates(n,16,11703))
    profile={}
    mapping={}
    for key in range(5):
        rows=[ops for ops in pilots if len(ops)==2 and bucket(ops)==key][:6]
        if not rows:
            mapping[key]=256
            continue
        trials={block:[] for block in (0,128,256,512)}
        for index,ops in enumerate(rows):
            order=np.roll(list(trials),index).tolist()
            for block in order:
                launch(state,ops,block)
                a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(2):
                    launch(state,ops,block)
                b.record()
                b.synchronize()
                trials[block].append(a.elapsed_time(b)/2)
        profile[key]={b:median(x) for b,x in trials.items()}
        mapping[key]=min(profile[key],key=profile[key].get)
    return mapping,profile,perf_counter()-start


def sweep(state,groups,policy,mapping):
    reset(state)
    torch.cuda.synchronize()
    start=perf_counter()
    for ops in groups:
        if len(ops)==1 or policy=='original':
            block=0
        elif policy=='fixed':
            block=256
        else:
            block=mapping[bucket(ops)]
        launch(state,ops,block)
    torch.cuda.synchronize()
    return perf_counter()-start


def bench(n,cycles,reps):
    circuit=gates(n,cycles,67329)
    groups=group(circuit)
    size=1<<n
    if 8*size+(1<<30)>torch.cuda.mem_get_info()[0]:
        raise RuntimeError('Insufficient device memory for state and scratch')
    state=torch.empty((size,2),device='cuda')
    reset(state)
    mapping,profile,training=train(state,n)
    ids=np.arange(size) if n<=16 else np.random.default_rng(99173).integers(size,size=65536)
    ids=torch.as_tensor(ids,device='cuda')
    cpu=cpu_reference(n,circuit) if n<=16 else None
    baseline=None
    times={p:[] for p in ('original','fixed','trained')}
    errors={}
    norms={}
    # Rotate order between repeats. First pass warms each full circuit.
    for rep in range(reps+1):
        order=np.roll(list(times),max(rep-1,0)).tolist()
        for policy in order:
            elapsed=sweep(state,groups,policy,mapping)
            if rep:
                times[policy].append(elapsed)
            probes=state[ids].cpu().numpy().view(np.complex64).ravel()
            if baseline is None:
                baseline=probes.copy()
            if cpu is not None:
                assert np.max(abs(cpu-probes))<2e-6
            error=float(np.linalg.norm(baseline-probes)/np.linalg.norm(baseline))
            assert error<1e-5
            errors[policy]=error
            if rep==0:
                sums=torch.empty((size//1024,4),device='cuda',dtype=torch.float64)
                _stats[(len(sums),)](state,sums,1024)
                norms[policy]=sums[:,0].sum().item()
                assert abs(norms[policy]-1)<1e-4
                del sums
    return dict(qubits=n,cycles=cycles,gpu=torch.cuda.get_device_name(),sampled_amplitudes=len(ids),
                timings=times,median_seconds={p:median(ts) for p,ts in times.items()},relative_errors=errors,
                norms=norms,training_seconds=training,chosen_blocks=mapping,pilot_median_ms=profile)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--qubits',type=int,default=30)
    p.add_argument('--cycles',type=int,default=12)
    p.add_argument('--reps',type=int,default=3)
    args=p.parse_args()
    print(json.dumps(dict(validation=bench(15,3,1),workload=bench(args.qubits,args.cycles,args.reps)),indent=2))
