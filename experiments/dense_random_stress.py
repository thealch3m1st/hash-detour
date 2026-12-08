"""Dense random-circuit sampling with an in-place GPU statevector and inverse check."""
import argparse
import json
from time import perf_counter

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _gate(state, target, partner, ar, ai, br, bi, inverse:tl.constexpr, B:tl.constexpr):
    pair=tl.program_id(0).to(tl.int64)*B+tl.arange(0,B)
    mask=tl.cast(target,tl.int64)
    lo=(pair & (mask-1)) | ((pair & ~(mask-1))<<1)
    hi=lo | mask
    x=tl.load(state+2*lo).to(tl.float32)
    y=tl.load(state+2*lo+1).to(tl.float32)
    u=tl.load(state+2*hi).to(tl.float32)
    v=tl.load(state+2*hi+1).to(tl.float32)
    sign=tl.where((lo & tl.cast(partner,tl.int64))!=0,-1.,1.)
    if inverse:
        u=u*sign
        v=v*sign
        ai=-ai
        br=-br
        bi=-bi
    xr=ar*x-ai*y+br*u-bi*v
    xi=ar*y+ai*x+br*v+bi*u
    ur=-br*x-bi*y+ar*u+ai*v
    ui=-br*y+bi*x+ar*v-ai*u
    if not inverse:
        ur=ur*sign
        ui=ui*sign
    tl.store(state+2*lo,xr)
    tl.store(state+2*lo+1,xi)
    tl.store(state+2*hi,ur)
    tl.store(state+2*hi+1,ui)


@triton.jit
def _stats(state, stats, B:tl.constexpr):
    block=tl.program_id(0)
    i=block.to(tl.int64)*B+tl.arange(0,B)
    re=tl.load(state+2*i).to(tl.float64)
    im=tl.load(state+2*i+1).to(tl.float64)
    p=re*re+im*im
    tl.store(stats+4*block,tl.sum(p,0))
    tl.store(stats+4*block+1,tl.sum(p*p,0))
    tl.store(stats+4*block+2,tl.sum(re,0))
    tl.store(stats+4*block+3,tl.sum(im,0))


def gates(n,cycles,seed):
    rng=np.random.default_rng(seed)
    out=[]
    for _ in range(cycles):
        order=rng.permutation(n)
        for j,q in enumerate(order):
            p=int(order[j-1]) if j%2 else -1
            v=rng.normal(size=4)
            v/=np.linalg.norm(v)
            out.append((int(q),p,*map(float,v)))
    return out


def evolve(state,circuit,inverse=False):
    size=len(state)
    torch.cuda.synchronize()
    start=perf_counter()
    for q,p,*v in reversed(circuit) if inverse else circuit:
        _gate[(size//512,)](state,1<<q,1<<p if p>=0 else 0,*v,inverse,256)
    torch.cuda.synchronize()
    return perf_counter()-start


def cpu_reference(n,circuit):
    amp=np.full(1<<n,2**(-n/2),np.complex128)
    for q,p,ar,ai,br,bi in circuit:
        a,b=complex(ar,ai),complex(br,bi)
        pair=amp.reshape(-1,2,1<<q)
        x,y=pair[:,0].copy(),pair[:,1].copy()
        pair[:,0]=a*x+b*y
        pair[:,1]=-b.conjugate()*x+a.conjugate()*y
        if p>=0:
            sel=[slice(None)]*n
            sel[n-1-p]=sel[n-1-q]=1
            amp.reshape((2,)*n)[tuple(sel)]*=-1
    return amp


def sample(state,block_mass,count,seed):
    cdf=torch.cumsum(block_mass,0)
    gen=torch.Generator(device='cuda').manual_seed(seed)
    samples=[]
    uniforms=[]
    for offset in range(0,count,4096):
        u=torch.rand(min(4096,count-offset),device='cuda',dtype=torch.float64,generator=gen)*cdf[-1]
        blocks=torch.searchsorted(cdf,u,right=True).clamp_max(len(cdf)-1)
        local=u-torch.where(blocks>0,cdf[(blocks-1).clamp_min(0)],0.)
        rows=state.view(-1,1024,2)[blocks].double()
        probs=rows.square().sum(-1).cumsum(-1)
        idx=torch.searchsorted(probs,local[:,None],right=True).flatten().clamp_max(1023)
        samples.append((blocks*1024+idx).cpu().numpy())
        if len(state)<=65536:
            uniforms.append(u.cpu().numpy())
    return np.concatenate(samples),uniforms


def run(n,cycles,seed,shots):
    size=1<<n
    assert 10<=n<=35
    free,total=torch.cuda.mem_get_info()
    if 8*size + (1<<30) > free:
        raise RuntimeError(f'{free} bytes available for a {8*size}-byte vector and scratch')
    circuit=gates(n,cycles,seed)
    torch.cuda.reset_peak_memory_stats()
    state=torch.empty((size,2),device='cuda',dtype=torch.float32)
    state[:,0].fill_(2**(-n/2))
    state[:,1].zero_()
    seconds=evolve(state,circuit)
    summary=torch.empty((size//1024,4),device='cuda',dtype=torch.float64)
    _stats[(len(summary),)](state,summary,1024)
    mass,collision,_,_=summary.sum(0).tolist()
    draws,uniforms=sample(state,summary[:,0],shots,seed+1)
    comparison={}
    if n<=16:
        actual=state.cpu().numpy().view(np.complex64).ravel().astype(np.complex128)
        start=perf_counter()
        expected=cpu_reference(n,circuit)
        cpu_s=perf_counter()-start
        err=float(abs(actual-expected).max())
        assert err<2e-6
        assert np.array_equal(np.searchsorted(np.cumsum(abs(actual)**2),np.concatenate(uniforms),side='right'),draws)
        comparison=dict(cpu_reference_seconds=cpu_s,max_amplitude_error=err)
    reverse_s=evolve(state,circuit,True)
    _stats[(len(summary),)](state,summary,1024)
    rev_mass,_,re,im=summary.sum(0).tolist()
    fidelity=(re*re+im*im)/(size*rev_mass)
    assert abs(mass-1)<1e-4 and abs(rev_mass-1)<2e-4 and abs(fidelity-1)<1e-6
    return dict(qubits=n,cycles=cycles,amplitudes=size,state_bytes=size*8,seed=seed,
                single_qubit_gates=len(circuit),cz_gates=sum(g[1]>=0 for g in circuit),
                initial_state='uniform plus',seconds=seconds,inverse_seconds=reverse_s,norm_squared=mass,
                participation_ratio=mass*mass/collision,return_fidelity=fidelity,shots=shots,
                gpu=torch.cuda.get_device_name(),free_bytes_at_start=free,total_gpu_bytes=total,
                peak_torch_bytes=torch.cuda.max_memory_allocated(),**comparison),draws


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--qubits',type=int,required=True)
    p.add_argument('--cycles',type=int,default=12)
    p.add_argument('--shots-file')
    args=p.parse_args()
    check,_=run(16,args.cycles,67329,8192)
    result,samples=run(args.qubits,args.cycles,67329,8192*129 if args.shots_file else 8192)
    if args.shots_file: np.save(args.shots_file,samples)
    print(json.dumps(dict(validation=check,workload=result),indent=2))
