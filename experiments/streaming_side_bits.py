"""Causal side channel: choose codewords with bounded lookahead, rank the padding immediately."""
import json
import numpy as np
from bench_trace_messages import SEED, LENGTHS, crc_byte, input_message
from switching_traces import code, PAD, PAD_NEIGHBORS, LOW_MASK, DECODE, WAYS, options

N, H = 8192, 128
WIDTH = np.array([int(x).bit_length()-1 for x in WAYS])
PAD_RANK = np.empty((len(PAD),len(PAD)), np.int16)
for pool in PAD_NEIGHBORS:
    PAD_RANK[np.arange(len(PAD))[:,None], pool] = np.arange(pool.shape[1])


def generate(name, seed=SEED):
    rng = np.random.default_rng(seed+int(name=='crc'))
    x=rng.integers(65536,size=N)
    init=code[x] | (rng.choice(PAD,N)<<20)
    states=[x]
    source=[]
    for _ in range(H):
        byte=rng.integers(256,size=N)
        if name=='walk':
            byte=byte&1
            x=(x+2*byte-1)&65535
        else:
            x=crc_byte(x,byte)
        states.append(x)
        source.append(byte)
    return np.asarray(states),np.asarray(source),init


def edges(prev, candidates, valid):
    dist=np.bitwise_count(prev[:,:,None]^candidates[:,None,:]).astype(int)
    return (dist<=8) & valid[:,None,:], np.maximum(8-dist,0)//2


def first_choice(old, upcoming):
    # Score a path lexicographically: most reachable writes, then largest
    # combined integer pad capacity. One extra write outweighs all the bits
    # that could fit in this window.
    write_score = 1 + len(upcoming) * int(WIDTH.max())
    future=np.zeros_like(upcoming[-1][0],dtype=int)
    for j in reversed(range(len(upcoming))):
        prev = upcoming[j-1][0] if j else old[:,None]
        candidates, valid = upcoming[j]
        legal, k = edges(prev,candidates,valid)
        score=np.where(legal,write_score+WIDTH[k]+future[:,None,:],-1)
        if j:
            future=np.maximum(0,score.max(axis=2))
    score=score[:,0,:]
    pick=score.argmax(axis=1)
    idx=np.arange(len(old))
    return score[idx,pick]>=0, candidates[idx,pick], k[idx,0,pick]


def side_chunk(side,ids,offset,width):
    a=offset//8
    raw=side[ids,a].astype(np.uint32) | (side[ids,a+1].astype(np.uint32)<<8)
    return (raw>>(offset%8)) & ((1<<width)-1)


def verify_received(name,frames,steps,source,side,lengths,n_bits):
    # Receiver has only snapshots and the public code. Derive all payloads and
    # side widths, including the final accepted write before a dead end.
    offsets=np.zeros_like(n_bits)
    for t in range(H):
        ids=np.flatnonzero(lengths>t)
        if not len(ids):
            break
        a,b=frames[t,ids],frames[t+1,ids]
        assert np.all(np.bitwise_count(b)==16) and np.all(np.bitwise_count(a^b)==8)
        x,y=DECODE[a&LOW_MASK],DECODE[b&LOW_MASK]
        assert np.array_equal(x,steps[t,ids]) and np.array_equal(y,steps[t+1,ids])
        if name=='walk':
            change=(y-x)&65535
            assert np.all((change==1)|(change==65535))
            payload=change==1
        elif name=='register':
            payload=y
        else:
            from bench_trace_messages import SYNDROME
            payload=np.array([SYNDROME[v] for v in y^crc_byte(x,0)])
        assert np.array_equal(payload,source[t,ids])
        pa,pb=np.searchsorted(PAD,a>>20),np.searchsorted(PAD,b>>20)
        assert np.array_equal(PAD[pa],a>>20) and np.array_equal(PAD[pb],b>>20)
        k=np.bitwise_count((a^b)>>20)//2
        width=WIDTH[k]
        rank=PAD_RANK[pa,pb]
        assert np.all(rank < (1<<width))
        assert np.array_equal(rank,side_chunk(side,ids,offsets[ids],width))
        offsets[ids]+=width
    assert np.array_equal(offsets,n_bits)


def run(name, lookaheads=(0,1,2), seed=SEED, inspect_run=None, trace_inputs=None, side_seed=None):
    states,source,init=generate(name, seed) if trace_inputs is None else trace_inputs
    count=len(init)
    assert np.all(np.bitwise_count(init)==16)
    if side_seed is None:
        side_seed = 85193+int(name=='crc')
    side=np.random.default_rng(side_seed).integers(256,size=(count,H+2),dtype=np.uint8)
    opts=[options(x) for x in states]
    methods=[]
    for ahead in lookaheads:
        frames=np.zeros((H+1,count),np.uint32)
        frames[0]=init
        lengths=np.zeros(count,int)
        offsets=np.zeros(count,int)
        ids=np.arange(count)
        rows=[]
        for t in range(H):
            if len(ids):
                upcoming=[(v[ids],ok[ids]) for v,ok in opts[t+1:min(t+ahead+2,H+1)]]
                old=frames[t,ids]
                keep,lo,k=first_choice(old&LOW_MASK,upcoming)
                ids,lo,k,old=ids[keep],lo[keep],k[keep],old[keep]
                widths=WIDTH[k]
                take=side_chunk(side,ids,offsets[ids],widths)
                pi=np.searchsorted(PAD,old>>20)
                pad=np.empty(len(ids),np.uint32)
                for j in np.unique(k):
                    use=k==j
                    pad[use]=PAD[PAD_NEIGHBORS[j][pi[use],take[use]]]
                frames[t+1,ids]=lo | (pad<<20)
                offsets[ids]+=widths
                lengths[ids]+=1
            if t+1 in LENGTHS:
                rows.append(dict(writes=t+1, reach=len(ids), mean_bits_per_write_if_reached=(
                    float(offsets[ids].mean()/(t+1)) if len(ids) else None)))
        verify_received(name,frames,states,source,side,lengths,offsets)
        diagnostic = (inspect_run(ahead, frames, states, source, opts, lengths, offsets)
                      if inspect_run is not None else {})
        methods.append((lengths,offsets,dict(lookahead=ahead, rows=rows,
            verified_writes=int(lengths.sum()), verified_side_bits=int(offsets.sum()),
            mean_length=float(lengths.mean()), median_length=float(np.median(lengths)),
            max_observed=int(lengths.max()),full_frames=int((lengths==H).sum()),
            mean_bits_per_trace=float(offsets.mean()), positive_side_traces=int((offsets>0).sum()),
            bits_per_emitted_write=float(offsets.sum()/lengths.sum()), **diagnostic)))
    # Exact full-frame capacity for the *identical successful prefixes*,
    # without charging any of the online methods for a longer comparison frame.
    w=np.zeros((count,3),object)
    w[:,0]=1
    oracle=np.zeros((len(methods),count),int)
    for t in range(1,1+max(int(lengths.max()) for lengths,_,_ in methods)):
        ok,k=edges(opts[t-1][0],*opts[t])
        w=(w[:,:,None]*np.where(ok,WAYS[k],0)).sum(axis=1)
        for i,(lengths,_,_) in enumerate(methods):
            at_end=lengths==t
            total=w[at_end].sum(axis=1)
            assert all(c>0 for c in total)
            oracle[i,at_end]=[int(c).bit_length()-1 for c in total]
    baseline=methods[0][0]
    for i,(lengths,offsets,record) in enumerate(methods):
        assert np.all(offsets<=oracle[i])
        delta=lengths-baseline
        record.update(offline_bits_per_same_write=float(oracle[i].sum()/lengths.sum()),
                      fraction_of_offline_bits=float(offsets.sum()/oracle[i].sum()),
                      paired_gain_in_writes=float(delta.mean()),
                      paired_gain_se=float(delta.std(ddof=1)/np.sqrt(count)) if count>1 else None)
    return [r for _,_,r in methods]


if __name__=='__main__':
    print(json.dumps(dict(streams=N,horizon=H,seed=SEED,side_seed=85193,workloads={
        name:run(name) for name in ('walk','crc')}),indent=2))
