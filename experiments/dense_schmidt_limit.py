"""Bound fidelity of a compressed state across one balanced qubit partition."""
import argparse
import json
from math import ceil

import numpy as np
import torch

from dense_random_stress import cpu_reference,evolve,gates


def bounds(n,cycles):
    dim=1<<(n//2)
    state=torch.empty((1<<n,2),device='cuda',dtype=torch.float32)
    state[:,0].fill_(2**(-n/2))
    state[:,1].zero_()
    circuit=gates(n,cycles,67329)
    elapsed=evolve(state,circuit)
    mat=torch.view_as_complex(state).reshape(dim,dim)
    # Accumulate tr(rho^2) exactly in tiles, retaining only one Gram tile.
    width=min(1024,dim)
    purity=torch.zeros((),device='cuda',dtype=torch.float64)
    norm=torch.zeros_like(purity)
    torch.backends.cuda.matmul.allow_tf32=False
    for i in range(0,dim,width):
        left=mat[i:i+width]
        for j in range(i,dim,width):
            gram=left @ mat[j:j+width].mH
            purity+=(1 if i==j else 2)*(torch.view_as_real(gram).square().sum(dtype=torch.float64))
            if i==j:
                norm+=gram.diagonal().real.sum(dtype=torch.float64)
    p=(purity/norm.square()).item()
    result=dict(qubits=n,cycles=cycles,cut_dimension=dim,purity=p,evolution_seconds=elapsed,
                minimum_rank_bound_at_99_percent=ceil(.99**2/p))
    if n<=16:
        cpu=cpu_reference(n,circuit)
        vals=np.linalg.svd(cpu.reshape(dim,dim),compute_uv=False)**2
        vals/=vals.sum()
        assert abs(sum(vals**2)-p)<2e-6
        result['actual_rank_at_99_percent']=int(np.searchsorted(vals.cumsum(),.99)+1)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--qubits',type=int,default=30)
    n=p.parse_args().qubits
    assert n%2==0
    print(json.dumps([bounds(16,d) for d in (1,3,6,12)]+[bounds(n,12)],indent=2))
