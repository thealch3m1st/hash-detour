"""Measure exact all-path capacity and recover both workload inputs and side bits."""
import argparse
import json
import random

import numpy as np
from switching_traces import code, PAD, WAYS, options
from trace_messages import encode, decode, suffix_counts, codes, LOW_MASK

LENGTHS = (1,2,4,8,16,32,64,128)
SEED = 19373


def crc_byte(state, byte):
    x = state ^ (byte << 8)
    for _ in range(8):
        x = ((x<<1) ^ np.where(x&32768,0x1021,0)) & 65535
    return x


SYNDROME = dict(zip(crc_byte(0,np.arange(256)).tolist(),range(256)))
assert len(SYNDROME)==256


def input_message(name, states):
    a = np.asarray(states[:-1],np.int64)
    b = np.asarray(states[1:],np.int64)
    if name=='walk':
        delta = (b-a) & 65535
        if not np.isin(delta,[1,65535]).all():
            raise ValueError("Invalid walk transition")
        return (delta==1).astype(np.uint8)
    return np.array([SYNDROME[v] for v in (b^crc_byte(a,0))],np.uint8)


def verify_small():
    # Enumerate both layers explicitly and sort by codeword and then pad.
    primary=(0,21,21)
    init=int(code[0]) | int(PAD[0])<<20
    def children(word,p):
        return [(int(pad)<<20)|low for low in codes(p) for pad in PAD
                if (word^((int(pad)<<20)|low)).bit_count()==8]
    counts=suffix_counts(primary,init)
    first=children(init,primary[1])
    total=sum(len(children(w,primary[2])) for w in first)
    assert total==counts[0][init&LOW_MASK]
    # Verify the physical ordering independent of both DP routines.
    test_ranks={0,1,225,(1<<(total.bit_length()-1))-1}
    offset=0
    for w in first:
        next_words=children(w,primary[2])
        for rank in test_ranks:
            if offset <= rank < offset+len(next_words):
                tr=[init,w,next_words[rank-offset]]
                assert encode(primary,init,rank)==tr
                assert decode(tr)==(primary,rank,total.bit_length()-1)
        offset+=len(next_words)


def bench(name, n, verify_limit):
    rng=np.random.default_rng(SEED+int(name=='crc'))
    verify_rng=random.Random(SEED+300+int(name=='crc'))
    x=rng.integers(65536,size=n)
    init=code[x] | (rng.choice(PAD,n)<<20)
    history=[x]
    inputs=[]
    weights=np.zeros((n,3),object)
    weights[:,0]=1
    prev,_=options(x)
    rows=[]
    example=None
    for t in range(1,LENGTHS[-1]+1):
        byte=rng.integers(256,size=n,dtype=np.int64)
        if name=='walk':
            byte=byte&1
            x=(x+2*byte-1)&65535
        else:
            x=crc_byte(x,byte)
        inputs.append(byte.astype(np.uint8))
        history.append(x)
        low,present=options(x)
        # Forward count over at most three possible codewords. Uniform pad
        # weights make the outgoing multiplicity independent of the old pad.
        diff=np.bitwise_count(prev[:,:,None]^low[:,None,:]).astype(int)
        factors=np.where((diff<=8)&present[:,None,:],WAYS[np.maximum(8-diff,0)//2],0)
        weights=(weights[:,:,None]*factors).sum(axis=1)
        prev=low
        if t not in LENGTHS:
            continue
        totals=weights.sum(axis=1)
        valid=np.flatnonzero(totals>0)
        caps=np.array([int(c).bit_length()-1 for c in totals[valid]],int)
        trials=verify_rng.sample(valid.tolist(),min(len(valid),verify_limit))
        tested_bits=0
        prim=np.stack(history)
        raw=np.stack(inputs)
        def roundtrip(i,message,capacity):
            p=tuple(map(int,prim[:,i]))
            trace=encode(p,int(init[i]),message)
            restored,value,width=decode(trace)
            original=input_message(name,restored)
            assert restored==p and value==message and width==capacity
            assert np.array_equal(original,raw[:,i])
            assert all(w.bit_count()==16 for w in trace)
            assert all((a^b).bit_count()==8 for a,b in zip(trace,trace[1:]))
            return trace
        for i in trials:
            cap=int(totals[i]).bit_length()-1
            roundtrip(i,verify_rng.getrandbits(cap),cap)
            tested_bits+=cap
        # Separate readable demonstration, deliberately select a fitting frame.
        eligible=valid[caps>=48]
        if example is None and len(eligible):
            i=int(eligible[0]); cap=int(totals[i]).bit_length()-1
            msg=int.from_bytes(b'\x05SPICY','big')<<(cap-48)
            trace=roundtrip(i,msg,cap)
            _,back,width=decode(trace)
            frame=(back>>(width-48)).to_bytes(6,'big')
            assert frame[1:1+frame[0]]==b'SPICY'
            example=dict(stream=i,writes=t,capacity=cap,words_hex=[f'{w:08x}' for w in trace],
                         decoded_side=frame[1:].decode(),decoded_primary=raw[:,i].tolist())
        rows.append(dict(writes=t,feasible=len(valid),streams=n,
                         avg_bits_when_feasible=float(caps.mean()) if len(valid) else None,
                         bits_per_write_when_feasible=float(caps.mean()/t) if len(valid) else None,
                         bits_per_requested_write_including_failures=float(caps.sum()/(n*t)),
                         decodable_positive_width=int((caps>0).sum()),
                         roundtrips=len(trials),verified_side_bits=tested_bits))
    return dict(rows=rows,example=example)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--streams',type=int,default=8192)
    ap.add_argument('--verify',type=int,default=256)
    args=ap.parse_args()
    verify_small()
    print(json.dumps(dict(seed=SEED,workloads={name:bench(name,args.streams,args.verify)
                                              for name in ('walk','crc')}),indent=2))
