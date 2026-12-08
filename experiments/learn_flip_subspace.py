"""Learn an invariant bitstring subspace and compile unseen Pauli rotations into it."""
import json
from statistics import median
from time import perf_counter

import numpy as np
import torch
import triton
import triton.language as tl

from dense_random_stress import _stats


def reduce_mask(mask,basis):
    coordinates=0
    for j,b in enumerate(basis):
        if mask & (1<<(b.bit_length()-1)):
            mask^=b
            coordinates|=1<<j
    return mask,coordinates


def learn(examples):
    basis=[]
    for before,after in examples:
        residue,_=reduce_mask(before^after,basis)
        if residue:
            basis.append(residue)
            basis.sort(reverse=True)
    return basis


def family(n,rng):
    groups=rng.permutation(n).reshape(-1,3)
    def draw(rng):
        flip=0
        for k in rng.choice(len(groups),size=int(rng.integers(1,4)),replace=False):
            i,j=rng.choice(groups[k],2,replace=False)
            flip^=(1<<int(i))|(1<<int(j))
        return flip
    return draw


def compile_gates(circuit,basis,initial):
    result=[]
    for x,z,theta,phi in circuit:
        residue,flip=reduce_mask(x,basis)
        if residue:
            raise ValueError('Gate connects a bitstring outside the learned subspace')
        diagonal=sum(((b&z).bit_count()%2)<<j for j,b in enumerate(basis))
        sign=(-1)**((initial&z).bit_count()%2)
        result.append((flip,diagonal,theta,phi*sign))
    return result


@triton.jit
def _write_phase(state,idx,z,re,im,cosz,sinz):
    pc=tl.inline_asm_elementwise("popc.b32 $0,$1;","=r,r",[(idx & z).to(tl.uint32)],
                                 dtype=tl.uint32,is_pure=True,pack=1)
    s=tl.where((pc&1)==0,sinz,-sinz)
    tl.store(state+2*idx,cosz*re+s*im)
    tl.store(state+2*idx+1,cosz*im-s*re)


@triton.jit
def _scalar_x(state,z,cosx,sinx,cosz,sinz,B:tl.constexpr):
    idx=tl.program_id(0).to(tl.int64)*B+tl.arange(0,B)
    re=tl.load(state+2*idx)
    im=tl.load(state+2*idx+1)
    _write_phase(state,idx,z,cosx*re+sinx*im,cosx*im-sinx*re,cosz,sinz)


@triton.jit
def _pauli(state,flip,z,cosx,sinx,cosz,sinz,B:tl.constexpr):
    i=tl.program_id(0).to(tl.int64)*B+tl.arange(0,B)
    pivot=flip & -flip
    low=(i & (pivot-1)) | ((i & ~(pivot-1))<<1)
    high=low^flip
    a=tl.load(state+2*low)
    b=tl.load(state+2*low+1)
    c=tl.load(state+2*high)
    d=tl.load(state+2*high+1)
    r0,i0=cosx*a+sinx*d,cosx*b-sinx*c
    r1,i1=cosx*c+sinx*b,cosx*d-sinx*a
    _write_phase(state,low,z,r0,i0,cosz,sinz)
    _write_phase(state,high,z,r1,i1,cosz,sinz)


def simulate(n,initial,circuit):
    state=torch.empty((1<<n,2),device='cuda',dtype=torch.float32)
    parameters=[(x,z,*map(float,(np.cos(t),np.sin(t),np.cos(p),np.sin(p)))) for x,z,t,p in circuit]
    times=[]
    for rep in range(4):
        state.zero_()
        if initial is None:
            state[:,0].fill_(len(state)**-.5)
        else:
            state[initial,0]=1
        torch.cuda.synchronize()
        start=perf_counter()
        for params in parameters:
            if params[0]:
                _pauli[(len(state)//512,)](state,*params,256)
            else:
                _scalar_x[(len(state)//256,)](state,*params[1:],256)
        torch.cuda.synchronize()
        if rep: times.append(perf_counter()-start)
    return state,times


def bench(n=30):
    rng=np.random.default_rng(71231)
    draw=family(n,rng)
    examples=[]
    for _ in range(6*n):
        before=int(rng.integers(1<<n))
        examples.append((before,before^draw(rng)))
    heldout=np.random.default_rng(98320)
    initial=int(heldout.integers(1<<n))
    circuit=[]
    for _ in range(120):
        diagonal=sum(1<<int(q) for q in heldout.choice(n,3,replace=False))
        circuit.append((draw(heldout),diagonal,*heldout.uniform(-np.pi,np.pi,2)))
    start=perf_counter()
    basis=learn(examples)
    encoded=compile_gates(circuit,basis,initial)
    compile_s=perf_counter()-start
    # A single physical X deliberately violates one of the triplet parities.
    try:
        compile_gates([(1,0,.1,0)],basis,initial)
    except ValueError:
        rejected=True
    else:
        raise AssertionError('Unseen parity-breaking flip should be rejected')
    packed,small_times=simulate(len(basis),0,encoded)
    dense,full_times=simulate(n,initial,circuit)
    indices=np.array([initial],np.int64)
    for b in basis:
        indices=np.concatenate([indices,indices^b])
    expanded=dense[torch.as_tensor(indices,device='cuda')]
    err=(torch.linalg.vector_norm(expanded-packed)/torch.linalg.vector_norm(expanded)).item()
    maximum=(expanded-packed).abs().max().item()
    sums=torch.empty((len(dense)//1024,4),device='cuda',dtype=torch.float64)
    _stats[(len(sums),)](dense,sums,1024)
    total=sums[:,0].sum().item()
    mass=expanded.double().square().sum().item()
    assert abs(total-mass)<1e-9 and abs(total-1)<1e-5 and err<1e-5
    random_baseline_rank=len(learn([(0,1<<q) for q in range(n)]))
    return dict(physical_qubits=n,packed_qubits=len(basis),dense_bytes=len(dense)*8,packed_bytes=len(packed)*8,
                training_examples=len(examples),heldout_gate_pairs=len(circuit),basis=basis,
                training_seed=71231,test_seed=98320,compile_seconds=compile_s,parity_break_rejected=rejected,
                unconstrained_single_qubit_flip_rank=random_baseline_rank,checked_amplitudes=len(packed),
                total_mass=total,reachable_mass=mass,max_component_error=maximum,relative_error=err,
                dense_seconds=full_times,packed_seconds=small_times,dense_median=median(full_times),
                packed_median=median(small_times),gpu=torch.cuda.get_device_name())


if __name__=='__main__':
    print(json.dumps(bench(),indent=2))
