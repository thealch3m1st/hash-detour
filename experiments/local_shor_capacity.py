"""Direct semiclassical Shor simulation with implicit modular-residue addresses on GPU."""
import json
import argparse
import math
import random
import sys
from time import perf_counter

import numpy as np
import torch
import triton
import triton.language as tl
from sympy import nextprime, isprime

from shor_recovery import extract


@triton.jit
def _stage(A, OUT, MASS, N:tl.constexpr, INV, C, S, SCALE,
           UPDATE:tl.constexpr, BLOCK:tl.constexpr):
    i = tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    valid = i<N
    src = ((i.to(tl.uint64)*INV.to(tl.uint64)) % N).to(tl.int64)
    re = tl.load(A+2*i,valid,other=0.).to(tl.float64)
    im = tl.load(A+2*i+1,valid,other=0.).to(tl.float64)
    pr = tl.load(A+2*src,valid,other=0.).to(tl.float64)
    pi = tl.load(A+2*src+1,valid,other=0.).to(tl.float64)
    br,bi = C*pr-S*pi, S*pr+C*pi
    if UPDATE:
        tl.store(OUT+2*i,(re+br)*SCALE,valid)
        tl.store(OUT+2*i+1,(im+bi)*SCALE,valid)
    else:
        plus = (re+br)*(re+br)+(im+bi)*(im+bi)
        minus = (re-br)*(re-br)+(im-bi)*(im-bi)
        p = tl.program_id(0)
        tl.store(MASS+2*p,tl.sum(plus,0)*0.25)
        tl.store(MASS+2*p+1,tl.sum(minus,0)*0.25)


def recover(y, n, denominator, base):
    hit = extract(y,n,denominator,base)
    if hit:
        return hit
    # A non-coprime phase numerator can expose a divisor of the true period.
    u,v = y,denominator
    last,current = 1,0
    while v:
        a,r = divmod(u,v)
        k = a*current+last
        if k >= n:
            break
        if k > 1:
            for m in range(2,17):
                candidate = k*m
                if candidate%2 or pow(base,candidate,n)!=1:
                    continue
                f=math.gcd(pow(base,candidate//2,n)-1,n)
                if 1<f<n:
                    return candidate,min(f,n//f),max(f,n//f)
        last,current = current,k
        u,v=v,r
    return None


def shot(n,base,seed,block=512):
    if not (1<n<1<<30 and math.gcd(base,n)==1):
        raise ValueError('Direct residue simulator requires a coprime base and N below 2^30')
    phase_bits=2*n.bit_length()
    m=base
    powers=[]
    for _ in range(phase_bits):
        powers.append(m)
        m=m*m%n
    rng=np.random.default_rng(seed)
    count=triton.cdiv(n,block)
    free,_=torch.cuda.mem_get_info()
    required=16*n+16*count
    if required>free-(512<<20):
        raise MemoryError(f'{required} allocation bytes, {free} free')
    torch.cuda.reset_peak_memory_stats()
    state=torch.zeros((n,2),dtype=torch.float32,device='cuda')
    state[1,0]=1.
    out=torch.empty_like(state)
    mass=torch.empty((count,2),dtype=torch.float64,device='cuda')
    y=0
    p0s=[]
    max_error=0.
    for l,m in enumerate(reversed(powers)):
        angle=-math.tau*y/(1<<(l+1))
        c,s=math.cos(angle),math.sin(angle)
        inv=pow(m,-1,n)
        _stage[(count,)](state,out,mass,n,inv,c,s,1.,False,block)
        p0,p1=mass.sum(0).cpu().tolist()
        total=p0+p1
        max_error=max(max_error,abs(total-1.))
        assert abs(total-1.)<1e-5
        p0s.append(p0/total)
        bit=int(rng.random()>=p0/total)
        sign=1-2*bit
        scale=.5/math.sqrt(p1 if bit else p0)
        _stage[(count,)](state,out,mass,n,inv,c*sign,s*sign,scale,True,block)
        y|=bit<<l
        state,out=out,state
    torch.cuda.synchronize()
    return dict(base=base,seed=seed,y=y,recovery=recover(y,n,1<<phase_bits,base),
                peak_gpu_bytes=torch.cuda.max_memory_allocated(),free_before_bytes=free,
                max_norm_error=max_error,p0=p0s)


def semiprime_near(target,rng):
    # Target a memory footprint. Choose the first distinct primes found in the
    # vicinity, without consulting their predecessors, orders or simulator shots.
    root=math.isqrt(target)
    p=int(nextprime(int(root*rng.uniform(.68,.93))))
    q=int(nextprime(target//p))
    return p*q


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capacity", action="store_true", help="size the last run to available GPU memory")
    capacity=parser.parse_args().capacity
    torch.cuda.init()
    available,_=torch.cuda.mem_get_info()
    maximum=int((available-(850<<20))/(16+16/512))
    rng=random.Random(681047)
    results=[]
    targets = [4_000_000, 95_000_000, min(maximum, (1<<30)-100_000)] if capacity else []
    for n in [77] + [semiprime_near(target,rng) for target in targets]:
        trials=[]
        for j in range(10):
            a=2 if n==77 else rng.randrange(2,n-1)
            while math.gcd(a,n)!=1:
                a=rng.randrange(2,n-1)
            seed=44701+j
            t=perf_counter()
            row=shot(n,a,seed)
            row['seconds']=perf_counter()-t
            trials.append(row)
            print(n,n.bit_length(),'bits shot',j+1,round(row['seconds'],2),'s',row['recovery'],file=sys.stderr,flush=True)
            torch.cuda.empty_cache()
            if row['recovery']:
                _,p,q=row['recovery']
                assert 1<p<q and p*q==n and isprime(p) and isprime(q)
                break
        results.append(dict(n=n,bits=n.bit_length(),phase_bits=2*n.bit_length(),shots=trials))
    print(json.dumps(dict(device=torch.cuda.get_device_name(),dtype='complex64 with FP64 probability reductions',cases=results),indent=2))


if __name__=='__main__':
    main()
