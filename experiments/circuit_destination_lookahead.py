"""Encode full mixer destination ranks from the archived wide-circuit replay workload."""
import json
from pathlib import Path

import numpy as np

from bench_wide_hybrid import CASES, basis
from streaming_side_bits import H, N, PAD, WIDTH, code, run


def label_inputs(case, recorded):
    groups, width, compatibility, depth, seed = case
    keys, _, pairs, _, _, _ = basis(groups, width, compatibility, seed)
    n = groups*width
    assert len(keys) == recorded['feasible'] and depth == recorded['depth']
    rng = np.random.default_rng(40000+n)
    parents = rng.integers(len(keys),size=N)
    start_gate = rng.integers(n,size=N)
    # As in wide_edit_replay, follow the destination branch for each gate
    # with the sampled parent held fixed, including a self-loop if blocked.
    destinations = np.tile(parents,(n,1))
    for q,(left,right) in enumerate(pairs):
        for src,dst in ((left,right),(right,left)):
            idx = np.searchsorted(src,parents).clip(max=len(src)-1)
            match = src[idx]==parents
            destinations[q,match] = dst[idx[match]]
    ranks = np.vstack([parents,destinations[(start_gate+np.arange(H)[:,None])%n,np.arange(N)]])
    limbs = [(ranks>>shift)&65535 for shift in (0,16)]
    assert np.array_equal(limbs[0] | (limbs[1]<<16), ranks)
    return [(states,code[states[0]] | (rng.choice(PAD,N)<<20)) for states in limbs]


def experiment(case, recorded, lookaheads=(0,6,7,8), inspect_limb=None):
    n=case[0]*case[1]
    result=measure_labels(label_inputs(case,recorded),lookaheads,inspect_limb)
    return dict(qubits=n,parent_gate_seed=40000+n,**result)


def measure_labels(limbs,lookaheads,inspect_limb=None):
    results = []
    for j,(states,init) in enumerate(limbs):
        stats = {}
        def remember(ahead,frames,states,source,opts,lengths,offsets):
            swaps = np.bitwise_count((frames[1:]^frames[:-1])>>20)//2
            prefix = np.vstack([np.zeros(N,int),np.cumsum(WIDTH[swaps],axis=0)])
            assert np.array_equal(prefix[lengths,np.arange(N)],offsets)
            stats[ahead]=(lengths,prefix)
            if inspect_limb is not None:
                inspect_limb(j,ahead,frames,lengths)
            return {}
        run('register',lookaheads,inspect_run=remember,trace_inputs=(states,states[1:],init),
            side_seed=60000+j)
        results.append(stats)
    methods=[]
    for h in results[0]:
        length = np.minimum(results[0][h][0],results[1][h][0])
        bits = [int(r[h][1][length,np.arange(N)].sum()) for r in results]
        methods.append(dict(lookahead=h,verified_full_rank_writes=int(length.sum()),side_bits_by_limb=bits,
                            mean_writes=float(length.mean()),full_128=int((length==H).sum()),
                            side_bits_per_rank_write=sum(bits)/int(length.sum())))
    return dict(streams=N,writes_requested=H,methods=methods)


if __name__=='__main__':
    saved = json.loads((Path(__file__).resolve().parents[1]/'results/wide_hybrid.json').read_text())
    print(json.dumps([experiment(case,record) for case,record in zip(CASES,saved['cases'],strict=True)
                      if record['qubits'] in (64,512)],indent=2))
