"""Compare gate destinations and independent measured bitstrings from the same circuit."""
import argparse
import json

import numpy as np

from bench_label_devices import benchmark_labels
from dense_random_stress import gates
from streaming_side_bits import H, N, PAD, code, options


def oracle(states):
    # Every pad can realize each admissible even distance. Only the three
    # representations of a limb need to be tracked to decide reachability.
    old,_=options(states[0])
    live=np.zeros_like(old,dtype=bool)
    live[:,0]=True
    depth=np.zeros(N,int)
    for x in states[1:]:
        new,present=options(x)
        live=(live[:,:,None] & (np.bitwise_count(old[:,:,None]^new[:,None,:])<=8)).any(axis=1)&present
        depth+=live.any(axis=1)
        old=new
    return depth


def compare(ranks):
    rng=np.random.default_rng(42031)
    limbs=[]
    for shift in (0,16):
        digits=(ranks>>shift)&65535
        limbs.append((digits,code[digits[0]]|(rng.choice(PAD,N)<<20)))
    max_prefix=np.minimum(*(oracle(states) for states,_ in limbs))
    result=benchmark_labels(limbs,(0,6,12))
    assert all(r['verified_full_rank_writes']<=max_prefix.sum() for r in result['metrics']['methods'])
    result.update(max_possible_full=int((max_prefix==H).sum()),max_possible_mean=float(max_prefix.mean()),
                  max_possible_standard_error=float(max_prefix.std(ddof=1)/np.sqrt(N)),
                  max_possible_reach=[int((max_prefix>=t).sum()) for t in range(H+1)],
                  possible_first=int((max_prefix>=1).sum()),max_possible_longest=int(max_prefix.max()),
                  repeated_fraction=float(np.mean(ranks[1:]==ranks[:-1])))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('shots')
    p.add_argument('circuit_result')
    args=p.parse_args()
    meta=json.load(open(args.circuit_result))['workload']
    n=meta['qubits']
    assert n<=32
    measured=np.load(args.shots).reshape(H+1,N)
    assert measured.min()>=0 and measured.max()<1<<n
    qs=np.array([q for q,*_ in gates(n,meta['cycles'],meta['seed'])])
    rng=np.random.default_rng(80333)
    parents=rng.integers(1<<n,size=N)
    starts=rng.integers(len(qs)-H+1,size=N)
    target=qs[starts+np.arange(H)[:,None]]
    partners=np.vstack([parents,parents ^ (1<<target)])
    uniform=rng.integers(1<<n,size=measured.shape)
    print(json.dumps(dict(qubits=n,gate_partners=compare(partners),measurements=compare(measured),
                          uniform_control=compare(uniform)),indent=2))
