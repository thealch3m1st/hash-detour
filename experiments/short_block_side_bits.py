"""Use the full-trace enumerative codec with only two or three writes buffered."""
import json
import numpy as np
from streaming_side_bits import generate, N, H
from bench_trace_messages import input_message
from trace_messages import suffix_counts, encode, decode, LOW_MASK


def bench(name):
    states, source, initial=generate(name)
    rng=np.random.default_rng(85193+int(name=='crc'))
    side=np.hstack([rng.integers(256,size=(N,H+2),dtype=np.uint8), rng.integers(256,size=(N,H),dtype=np.uint8)])
    results=[]
    for block in (2,3):
        lengths=[]
        offsets=[]
        for i in range(N):
            # A complete source buffer is convenient for the benchmark. The
            # encoder below is only given the next block's primary values.
            message=int.from_bytes(side[i].tobytes(),'little')
            trace=[int(initial[i])]
            written=0
            used=0
            while written<H:
                window=tuple(map(int,states[written:min(H,written+block)+1,i]))
                size=len(window)-1
                while size:
                    p=window[:size+1]
                    total=suffix_counts(p,trace[-1])[0][trace[-1]&LOW_MASK]
                    if total:
                        break
                    size-=1
                if not size:
                    break
                width=total.bit_length()-1
                rank=(message>>used)&((1<<width)-1)
                trace.extend(encode(p,trace[-1],rank)[1:])
                used+=width
                written+=size
                if size<len(window)-1:
                    break
            # Fixed-size blocks, plus an optional final short block at EOF.
            # The receiver has no access to the next failed payload or side data.
            restored=0
            read=0
            primary=[]
            for t in range(0,len(trace)-1,block):
                chunk=trace[t:t+block+1]
                p,rank,width=decode(chunk)
                if not primary:
                    primary.append(p[0])
                primary.extend(p[1:])
                restored |= rank<<read
                read+=width
            if written:
                assert np.array_equal(input_message(name,primary),source[:written,i])
                assert np.array_equal(primary,states[:written+1,i])
            assert read==used and restored==message% (1<<used)
            lengths.append(written)
            offsets.append(used)
        results.append(dict(lookahead=block-1,mean_length=float(np.mean(lengths)),
            full_frames=lengths.count(H),max_observed=max(lengths),positive_side_traces=sum(x>0 for x in offsets),
            verified_writes=sum(lengths),verified_side_bits=sum(offsets),
            bits_per_emitted_write=sum(offsets)/sum(lengths)))
    return results

if __name__=='__main__':
    print(json.dumps(dict(streams=N,horizon=H,workloads={n:bench(n) for n in ('walk','crc')}),indent=2))
