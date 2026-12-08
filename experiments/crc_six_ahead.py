"""Paired CRC lookahead search, including decision scores on exceptional streams."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from functools import partial
from itertools import combinations

import numpy as np

from crc_lookahead_stops import compare_winner, trace_stop
from streaming_side_bits import H, LOW_MASK, N, SEED, WIDTH, run


def replay(i, paths, states, source, opts):
    legal_words = [list(map(int, words[i, valid[i]])) for words, valid in opts]

    @lru_cache(None)
    def best(t, old, last):
        """Writes reachable, then side bits, through the indicated last write."""
        if t > last:
            return 0, 0
        return max((score(t, old, w, last) for w in legal_words[t]
                    if (old ^ w).bit_count() <= 8), default=(0, 0))

    def score(t, old, new, last):
        bits = int(WIDTH[(8 - (old ^ new).bit_count()) // 2])
        length, rest = best(t+1, new, last)
        return 1+length, bits+rest

    decisions = []
    for left,right in combinations(paths, 2):
        lframes,ll,_ = paths[left]
        rframes,rl,_ = paths[right]
        found_first = found_depth = False
        for t in range(1, 1+int(min(ll[i],rl[i]))):
            old = int(lframes[t-1,i]) & LOW_MASK
            if old != int(rframes[t-1,i]) & LOW_MASK:
                continue
            a,b = (int(f[t,i]) & LOW_MASK for f in (lframes,rframes))
            if a == b:
                continue
            candidates = [w for w in legal_words[t] if (old^w).bit_count()<=8]
            scores = {h:{f'{w:05x}':score(t,old,w,min(H,t+h)) for w in candidates}
                      for h in (left,right)}
            for h,w in ((left,a),(right,b)):
                assert f'{w:05x}' == max(scores[h], key=scores[h].get)
            ends = {f'{w:05x}': t-1+score(t,old,w,H)[0] for w in candidates}
            depth_difference = ends[f'{a:05x}'] != ends[f'{b:05x}']
            if not found_first or (depth_difference and not found_depth):
                decisions.append(dict(policies=[left,right],write=t,crc=f'{states[t,i]:04x}',
                                      chosen=[f'{a:05x}',f'{b:05x}'],window_scores=scores,
                                      last_reachable_write=ends,first_divergence=not found_first))
            found_first = True
            found_depth |= depth_difference
            if found_depth:
                break
    details = compare_winner(i, paths={h:(p[0],p[1]) for h,p in paths.items()},
                             states=states, opts=opts)
    for row in details['replays']:
        frames,lengths,offsets = paths[row['lookahead']]
        row['side_bits'] = int(offsets[i])
    h = max(paths,key=lambda k: (paths[k][1][i],k))
    frames,lengths,offsets = paths[h]
    details.update(decisions=decisions,stop=trace_stop(i,frames,states,source,opts,
                                          int(lengths[i]),int(offsets[i])))
    return details


def cohort(seed, lookaheads=(4,5,6), threshold=49):
    paths = {}
    examples = []
    def inspect(h,frames,states,source,opts,lengths,offsets):
        paths[h] = frames,lengths,offsets
        if h == lookaheads[-1]:
            # All records, plus the largest same-stream gains in each cohort.
            ids = set(np.flatnonzero(np.maximum.reduce([p[1] for p in paths.values()])>threshold))
            for a,b in zip(lookaheads,lookaheads[1:]):
                ids.add(int(np.argmax(paths[b][1]-paths[a][1])))
            examples.extend(replay(int(i),paths,states,source,opts) for i in sorted(ids))
        return {f'past_{threshold}':int((lengths>threshold).sum())}
    methods=run('crc',lookaheads,seed,inspect)
    return dict(primary_rng_seed=seed+1,methods=methods,examples=examples)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-lookahead', type=int, default=4)
    parser.add_argument('--threshold', type=int, default=49)
    parser.add_argument('--batches', type=int, default=80)
    parser.add_argument('--previous-batches', type=int, default=5)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    evaluate = partial(cohort, lookaheads=tuple(range(args.first_lookahead,args.first_lookahead+3)),
                       threshold=args.threshold)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        result = list(pool.map(evaluate,range(SEED,SEED+args.batches)))
    print(json.dumps(dict(streams_per_batch=N,side_rng_seed=85194,previous_batches=args.previous_batches,
                          horizon=H,batches=result),separators=(',',':')))
