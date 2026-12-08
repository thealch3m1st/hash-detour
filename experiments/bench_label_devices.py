"""Time identical bounded-window label encoding on CPU and CUDA, checking all words."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from bench_wide_hybrid import CASES
from circuit_destination_lookahead import label_inputs, measure_labels
from streaming_side_bits import H, N, PAD, PAD_NEIGHBORS, WIDTH, options


def digest(frames):
    return hashlib.sha256(np.ascontiguousarray(frames,dtype=np.uint32).tobytes()).hexdigest()


def inputs(limbs):
    # Batch both 16-bit parts together. Each rank has a separate pad per limb.
    states=np.concatenate([x[0] for x in limbs],axis=1)
    initial=np.concatenate([x[1] for x in limbs])
    words,valid=options(states.ravel())
    words=words.reshape(H+1,-1,3)
    valid=valid.reshape(words.shape)
    dist=np.bitwise_count(words[:-1,:,:,None]^words[1:,:,None,:])
    k=(8-np.minimum(dist,8))//2
    reward=np.where(valid[1:,:,None,:] & (dist<=8),128+WIDTH[k],-10000)
    side=np.concatenate([np.random.default_rng(60000+j).integers(256,size=(N,H+2),dtype=np.uint8)
                         for j in range(2)])
    return dict(reward=reward.astype(np.int16),low=words.astype(np.int64),swaps=k,
                pad_index=np.searchsorted(PAD,initial>>20),initial=initial.astype(np.int64),
                neighbors=np.concatenate(PAD_NEIGHBORS[:5],axis=1).astype(np.int64),
                starts=np.cumsum([0]+[p.shape[1] for p in PAD_NEIGHBORS[:4]]),
                pad=PAD.astype(np.int64),side=side,width=WIDTH)


def encode(data,ahead):
    reward=data['reward']
    count=reward.shape[1]
    device=reward.device
    # After k updates, a choice at t can depend only on rows t through t+k-1.
    future=torch.zeros((H+1,count,3),dtype=reward.dtype,device=device)
    for j in range(ahead+1):
        score=reward+future[1:,:,None,:]
        if j<ahead:
            future[:-1]=score.amax(-1).clamp_min_(0)
        else:
            choice=score.argmax(-1)
    idx=torch.arange(count,device=device)
    prev=torch.zeros_like(idx)
    offset=torch.zeros_like(idx)
    live=torch.ones_like(idx,dtype=torch.bool)
    pi=data['pad_index']
    frames=torch.zeros((H+1,count),dtype=torch.int64,device=device)
    frames[0]=data['initial']
    for t in range(H):
        selected=choice[t,idx,prev]
        live=live & (reward[t,idx,prev,selected]>0)
        k=data['swaps'][t,idx,prev,selected].long()
        width=data['width'][k]
        pos=offset//8
        chunk=(data['side'][idx,pos].long() | (data['side'][idx,pos+1].long()<<8))
        rank=(chunk>>(offset%8)) & ((1<<width)-1)
        pi=data['neighbors'][pi,data['starts'][k]+rank]
        word=data['low'][t+1,idx,selected] | (data['pad'][pi]<<20)
        frames[t+1]=torch.where(live,word,0)
        offset+=width*live
        prev=selected
    return frames


def benchmark(qubits=64, first_lookahead=8):
    saved=json.loads((Path(__file__).resolve().parents[1]/'results/wide_hybrid.json').read_text())
    case,record=next((case,record) for case,record in zip(CASES,saved['cases'],strict=True)
                     if record['qubits']==qubits)
    horizons=tuple(range(first_lookahead,first_lookahead+3))
    result=benchmark_labels(label_inputs(case,record),horizons)
    result['metrics'].update(qubits=qubits,parent_gate_seed=40000+qubits)
    return result


def benchmark_labels(limbs,horizons):
    expected={}
    def remember(limb,h,frames,lengths):
        expected[limb,h]=digest(frames)
    assert (max(horizons)+1)*max(WIDTH)<128
    metrics=measure_labels(limbs,horizons,remember)
    prepared=inputs(limbs)
    torch.set_num_threads(4)
    records=[]
    for dev in ('cpu','cuda'):
        data={k:torch.tensor(v,device=dev) for k,v in prepared.items()}
        for h in horizons:
            seconds=[]
            for rep in range(4):
                if dev=='cuda':
                    torch.cuda.synchronize()
                start=perf_counter()
                output=encode(data,h)
                if dev=='cuda':
                    torch.cuda.synchronize()
                elapsed=perf_counter()-start
                if rep:
                    seconds.append(elapsed)
            both=output.cpu().numpy()
            for j in range(2):
                assert digest(both[:,j*N:(j+1)*N])==expected[j,h]
            records.append(dict(device=dev,lookahead=h,seconds=seconds,median_seconds=median(seconds)))
    return dict(metrics=metrics,cpu_threads=torch.get_num_threads(),gpu=torch.cuda.get_device_name(),
                timings=records)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qubits',type=int,default=64)
    parser.add_argument('--first-lookahead',type=int,default=8)
    args=parser.parse_args()
    print(json.dumps(benchmark(args.qubits,args.first_lookahead),indent=2))
