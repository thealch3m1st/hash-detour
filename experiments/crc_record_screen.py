"""Screen random CRC streams for an attainable prefix, then replay every survivor."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json

import numpy as np

from bench_trace_messages import crc_byte
from crc_six_ahead import replay
from streaming_side_bits import H, PAD, code, options, run


BATCH = 65536
TARGET = 69
LOOKAHEADS = (6,7,8)
CRC_TABLE = crc_byte(0,np.arange(256))


def screen(seed, target=TARGET, lookaheads=LOOKAHEADS):
    rng = np.random.default_rng(seed)
    initial = rng.integers(65536,size=BATCH)
    ids = np.arange(BATCH)
    crc = initial
    old,_ = options(crc)
    reachable = np.zeros_like(old,dtype=bool)
    reachable[:,0] = True
    history = np.empty((BATCH,0),np.uint8)
    for t in range(target):
        byte = rng.integers(256,size=len(ids),dtype=np.uint8)
        crc = ((crc<<8)&65535)^CRC_TABLE[(crc>>8)^byte]
        new,valid = options(crc)
        dist = np.bitwise_count(old[:,:,None]^new[:,None,:])
        reachable = (reachable[:,:,None] & (dist<=8)).any(axis=1) & valid
        keep = reachable.any(axis=1)
        if not np.any(keep):
            return []
        history = np.column_stack((history[keep],byte[keep]))
        ids,crc,old,reachable = ids[keep],crc[keep],new[keep],reachable[keep]
    extra=rng.integers(256,size=(len(ids),H-target),dtype=np.uint8)
    source=np.column_stack((history,extra)).T
    states=[initial[ids]]
    for byte in source:
        states.append(crc_byte(states[-1],byte.astype(np.int64)))
    states=np.asarray(states)
    assert np.array_equal(states[target], crc)
    init=code[states[0]] | (rng.choice(PAD,len(ids))<<20)
    paths={}
    records=[]
    def inspect(h,frames,steps,source,opts,lengths,offsets):
        paths[h] = frames,lengths,offsets
        if h == lookaheads[-1]:
            for i,idx in enumerate(ids):
                result=replay(i,paths,steps,source,opts)
                assert result['stop']['exact_longest_from_start'] >= target
                result.update(batch_seed=seed,screen_index=int(idx),initial_word=int(init[i]),
                              crc_bytes_hex=source[:,i].tobytes().hex())
                records.append(result)
        return {}
    run('crc',lookaheads,inspect_run=inspect,trace_inputs=(states,source,init))
    return records


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=900000)
    parser.add_argument('--batches',type=int,default=1024)
    parser.add_argument('--target',type=int,default=TARGET)
    parser.add_argument('--ahead',type=int,default=6)
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    seeds=range(args.seed,args.seed+args.batches)
    evaluate=partial(screen,target=args.target,lookaheads=tuple(range(args.ahead,args.ahead+3)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records=[row for group in pool.map(evaluate,seeds) for row in group]
    print(json.dumps(dict(seed_start=seeds.start,batches=len(seeds),streams_per_batch=BATCH,
                          target=args.target,records=records),indent=2))
