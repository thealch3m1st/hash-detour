"""Replay sampled carriers by feasible basis rank, including the final gate of wide circuits."""
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import triton
import triton.language as tl

from sparse_cpu import REPLAY_SEED
from bench_wide_hybrid import CASES, basis
from bounded_edit_round import round_state, decode_batch
from carrier_tables import initial
from sha_gpu import GpuCarrier, _carrier_kernel


@triton.jit
def _chunk(A, B, COST, CODE, PAD, COUNTS, KW, IDS, DST, SEEDS, GAMMA,
           START, END, M:tl.constexpr, SIZE:tl.constexpr, QUBITS:tl.constexpr, BLOCK:tl.constexpr):
    # A single thread block owns both branches of every sampled parent. A block
    # barrier makes their previous round's writes visible before advancing.
    for r in range(START, END):
        src = tl.where((r&1)==0, A, B)
        target = tl.where((r&1)==0, B, A)
        q = r%QUBITS
        gamma = tl.where(q==0, tl.load(GAMMA+r//QUBITS), 0)
        _carrier_kernel(src, COST, CODE, PAD, COUNTS, KW, target, M, 1, r%64,
                        tl.load(SEEDS+r), False, BLOCK, True, True, True, 0,
                        gamma, True, True, IDS, SIZE, DST+q*M)
        tl.debug_barrier()


def audit(case, recorded):
    groups, width, compatibility, depth, graph_seed = case
    n = groups*width
    keys, values, pairs, _, _, _ = basis(groups, width, compatibility, graph_seed)
    # Exercise both directions of the last physical qubit's rotation.
    parents = np.unique(np.r_[np.linspace(0,len(keys)-1,24,dtype=int), pairs[-1][0][0], pairs[-1][1][0]]).astype(np.int32)
    m = len(parents)
    destinations = np.tile(parents, (n,1))
    for q, (left, right) in enumerate(pairs):
        for a,b in ((left,right),(right,left)):
            p = np.searchsorted(a, parents).clip(max=len(a)-1)
            match = a[p]==parents
            destinations[q, match] = b[p[match]]
    # Independently verify decoded destinations by changing the physical vertex
    # in a mixed-radix assignment and checking membership in the feasible basis.
    for q in range(n):
        group, digit = q//width, q%width+1
        stride = (width+1)**group
        chosen = keys[parents]//stride%(width+1)
        candidate = keys[parents] + np.where(chosen==0, digit, -digit)*stride
        rank = np.searchsorted(keys, candidate).clip(max=len(keys)-1)
        allowed = ((chosen==0)|(chosen==digit)) & (keys[rank]==candidate)
        assert np.array_equal(destinations[q], np.where(allowed, rank, parents))
    seeds = np.random.default_rng(REPLAY_SEED).integers(1,2**31,n*depth,dtype=np.int64)
    assert hashlib.sha256(seeds.tobytes()).hexdigest()==recorded["seed_log_sha256"]
    gammas = np.array([1+3*i//depth for i in range(depth)], np.int32)
    gpu = GpuCarrier(bounded=True)
    upload = gpu._gpu
    dst = upload(destinations)
    ids, costs = upload(parents), upload(values[parents].astype(np.int32))
    draws, gamma_gpu = upload(seeds.astype(np.int32)), upload(gammas)
    first = upload(np.tile(initial[:,None], (1,2*m)))
    buffers = [first.clone(), torch.empty_like(first)]
    block = triton.next_power_of_2(2*m)
    gates = sorted({0, 1, 63, n-1, n, n*(depth//2), n*depth-1})
    snapshots = {}
    start = perf_counter()
    offset = 0
    for stop in sorted(set(gates)|{g-1 for g in gates if g}):
        while offset <= stop:
            end = min(offset+512,stop+1)
            _chunk[(1,)](*buffers, costs,gpu.code,gpu.padding,gpu.counts,gpu.kw,ids,dst,draws,
                         gamma_gpu,offset,end,m,len(keys),n,block,num_warps=1)
            offset = end
        snapshots[stop] = buffers[(stop+1)%2].cpu().numpy().copy()
    elapsed = perf_counter()-start
    # Check the fused replay byte for byte against separate GPU kernel launches
    # through the first layer, including its first gate on the highest qubit.
    buffers[0].copy_(first)
    for r in range(n):
        _carrier_kernel[(1,1)](buffers[r%2],costs,gpu.code,gpu.padding,gpu.counts,gpu.kw,
            buffers[(r+1)%2],m,1,r%64,int(seeds[r]),False,block,True,True,True,0,
            int(gammas[0]) if r==0 else 0,True,True,ids,len(keys),dst[r],num_warps=1)
        if r in snapshots:
            assert np.array_equal(snapshots[r],buffers[(r+1)%2].cpu().numpy())
    for r in gates:
        words = snapshots[r]
        prior = snapshots[r-1][:,:m] if r else np.tile(initial[:,None],(1,m))
        before = np.tile(round_state(prior[None],r%64)[0],(1,2))
        counts = np.bitwise_count(words)
        assert np.array_equal(counts,np.bitwise_count(before)) and counts.min()>=14 and counts.max()<=18
        decoded = decode_batch(words[None])
        assert np.array_equal(decoded[:,0], np.r_[parents, destinations[r%n]])
        phase = -int(gammas[r//n])*values[parents].astype(np.int32) if r%n==0 else np.zeros(m,np.int32)
        assert np.array_equal(decoded[:,1], np.r_[phase, phase+24]%32)
    print(n,"qubits: verified through gate",gates[-1]+1,file=sys.stderr,flush=True)
    return dict(qubits=n, gates_zero_based=gates, parents=parents.tolist(), seed_log_sha256=recorded["seed_log_sha256"],
                sampled_records=2*m*len(gates), replay_seconds=elapsed,
                final_record_sha256=hashlib.sha256(snapshots[gates[-1]].tobytes()).hexdigest())


if __name__ == "__main__":
    recorded = json.loads((Path(__file__).resolve().parents[1] / "results" / "wide_hybrid.json").read_text())
    select = {int(x) for x in sys.argv[1:]}
    print(json.dumps([audit(case, record) for case, record in zip(CASES,recorded["cases"],strict=True)
                      if not select or case[0]*case[1] in select],indent=2))
