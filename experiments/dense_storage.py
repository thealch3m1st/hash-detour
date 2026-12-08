"""Trade storage precision for memory, checking the entire output against complex64."""
import json
import statistics
from time import perf_counter

import torch
import triton
import triton.language as tl

from dense_random_stress import evolve,gates
from fused_dense_stress import group,launch


@triton.jit
def _init(state,B:tl.constexpr):
    i=tl.program_id(0).to(tl.int64)*B+tl.arange(0,B)
    # Store sqrt(N) times the normalized state to use the available dynamic range.
    tl.store(state+2*i,1.)
    tl.store(state+2*i+1,0.)


@triton.jit
def _compare(ref,state,out,B:tl.constexpr):
    block=tl.program_id(0)
    i=block.to(tl.int64)*B+tl.arange(0,B)
    a=tl.load(ref+2*i).to(tl.float32).to(tl.float64)
    b=tl.load(ref+2*i+1).to(tl.float32).to(tl.float64)
    x=tl.load(state+2*i).to(tl.float32).to(tl.float64)
    y=tl.load(state+2*i+1).to(tl.float32).to(tl.float64)
    tl.store(out+4*block,tl.sum(a*a+b*b,0))
    tl.store(out+4*block+1,tl.sum(x*x+y*y,0))
    tl.store(out+4*block+2,tl.sum(a*x+b*y,0))
    tl.store(out+4*block+3,tl.sum(a*y-b*x,0))


def forward(n,circuit,dtype,reps):
    size=1<<n
    state=torch.empty((size,2),dtype=dtype,device='cuda')
    groups=group(circuit)
    times=[]
    for rep in range(reps+1):
        _init[(size//1024,)](state,1024)
        torch.cuda.synchronize()
        start=perf_counter()
        for ops in groups:
            launch(state,ops,256)
        torch.cuda.synchronize()
        if rep: times.append(perf_counter()-start)
    return state,dict(seconds=times,median_seconds=statistics.median(times),state_bytes=state.numel()*state.element_size())


def compare30():
    n=30
    c=gates(n,12,67329)
    ref,base=forward(n,c,torch.float32,2)
    results={'fp32':base}
    for name,dtype in [('fp16',torch.float16),('fp8_e4m3',torch.float8_e4m3fn)]:
        state,record=forward(n,c,dtype,2)
        sums=torch.empty((len(state)//1024,4),device='cuda',dtype=torch.float64)
        _compare[(len(sums),)](ref,state,sums,1024)
        a,b,re,im=sums.sum(0).tolist()
        fidelity=(re*re+im*im)/(a*b)
        if not 0<=fidelity<1.000001:
            raise ValueError(f'Nonfinite fidelity at {name}')
        record.update(fidelity=fidelity,norm_squared=b/(1<<n))
        results[name]=record
        del state,sums
    return results


def larger():
    n=31
    circuit=gates(n,12,67329)
    state,result=forward(n,circuit,torch.float16,1)
    # Independent inverse implementation and a full overlap with the initial plus state.
    inverse=evolve(state,circuit,True)
    norm=re=im=0.
    for row in state.split(1<<21):
        part=row.double()
        norm+=part.square().sum().item()
        x,y=part.sum(0).tolist()
        re+=x
        im+=y
    fidelity=(re*re+im*im)/(len(state)*norm)
    assert fidelity>.99
    return dict(qubits=n,inverse_seconds=inverse,echo_fidelity=fidelity,echo_norm_squared=norm/len(state),**result)


if __name__=='__main__':
    records=compare30()
    torch.cuda.empty_cache()
    extra=larger() if records['fp16']['fidelity']>.99 else None
    print(json.dumps(dict(qubits=30,records=records,larger_local_run=extra),indent=2))
