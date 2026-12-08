"""Learn parity features of phase functions, then simulate one amplitude per feature vector."""
import json
from statistics import median
from time import perf_counter

import numpy as np
import torch
import triton
import triton.language as tl

from learn_flip_subspace import family,learn,reduce_mask,simulate


def features(address,basis):
    return sum(((address&b).bit_count()%2)<<j for j,b in enumerate(basis))


def compile_phase_circuit(circuit,basis):
    compiled=[]
    for x,z,theta,phi in circuit:
        residue,diagonal=reduce_mask(z,basis)
        if residue:
            raise ValueError('Phase function separates members of a learned class')
        compiled.append((features(x,basis),diagonal,theta,phi))
    return compiled


@triton.jit
def _verify(full,packed,table,out,scale,B:tl.constexpr):
    block=tl.program_id(0)
    idx=block.to(tl.int64)*B+tl.arange(0,B)
    key=(tl.load(table+(idx&1023)) ^ tl.load(table+1024+((idx>>10)&1023))
         ^ tl.load(table+2048+((idx>>20)&1023))).to(tl.int64)
    re=tl.load(full+2*idx).to(tl.float64)
    im=tl.load(full+2*idx+1).to(tl.float64)
    dr=re-scale*tl.load(packed+2*key).to(tl.float64)
    di=im-scale*tl.load(packed+2*key+1).to(tl.float64)
    tl.store(out+4*block,tl.sum(re*re+im*im,0))
    tl.store(out+4*block+1,tl.sum(dr*dr+di*di,0))
    tl.store(out+4*block+2,tl.max(tl.maximum(tl.abs(dr),tl.abs(di)),0))
    tl.store(out+4*block+3,tl.sum(((re!=0)|(im!=0)).to(tl.int32),0))


def bench(n=30):
    rng=np.random.default_rng(42721)
    draw=family(n,rng)
    # Recover each training parity mask from its binary phase signs on unit inputs.
    # The learner receives these responses, not the generator's hidden triples.
    probes=[1<<q for q in range(n)]
    training=[]
    for _ in range(180):
        z=draw(rng)
        responses=[(probe&z).bit_count()%2 for probe in probes]
        training.append(sum(bit<<q for q,bit in enumerate(responses)))
    heldout=np.random.default_rng(21358)
    circuit=[]
    for _ in range(120):
        x=sum(1<<int(q) for q in heldout.choice(n,3,replace=False))
        circuit.append((x,draw(heldout),*heldout.uniform(-np.pi,np.pi,2)))
    start=perf_counter()
    basis=learn([(0,z) for z in training])
    compiled=compile_phase_circuit(circuit,basis)
    compile_seconds=perf_counter()-start
    try:
        compile_phase_circuit([(2,1,.1,.1)],basis)
    except ValueError:
        rejected=True
    else:
        raise AssertionError('A symmetry-breaking Z was accepted')
    packed,ts=simulate(len(basis),None,compiled)
    full,td=simulate(n,None,circuit)
    table=np.array([features(i<<shift,basis) for shift in (0,10,20) for i in range(1024)],np.int32)
    out=torch.empty((len(full)//1024,4),device='cuda',dtype=torch.float64)
    _verify[(len(out),)](full,packed,torch.as_tensor(table,device='cuda'),out,
                         (len(packed)/len(full))**.5,1024)
    norm,error=out[:,:2].sum(0).tolist()
    relative_error=(error/norm)**.5
    nonzero=int(out[:,3].sum().item())
    assert nonzero==len(full) and abs(norm-1)<1e-5 and relative_error<1e-5
    return dict(physical_qubits=n,feature_bits=len(basis),training_functions=len(training),
                training_phase_probes=len(probes)*len(training),test_gate_pairs=len(circuit),
                unseen_phase_masks=sum(z not in training for _,z,_,_ in circuit),
                all_nonzero_full_amplitudes=nonzero,packed_amplitudes=len(packed),physical_per_class=len(full)//len(packed),
                membership_violation_rejected=rejected,compile_seconds=compile_seconds,
                full_bytes=len(full)*8,packed_bytes=len(packed)*8,full_seconds=td,packed_seconds=ts,
                full_median=median(td),packed_median=median(ts),relative_l2_error=relative_error,
                max_component_error=out[:,2].max().item(),norm_squared=norm,feature_masks=basis)


if __name__=='__main__':
    print(json.dumps(bench(),indent=2))
