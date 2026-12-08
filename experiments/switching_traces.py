"""Paired payload-stream experiment with exactly eight toggles per accepted write."""
import argparse
import json
from math import comb
import numpy as np

from carrier_tables import code, pads, words

FLIPS = 8
PAYLOADS = 1 << 16
LOW_MASK = (1 << 20) - 1
CODEBOOK = words[np.bitwise_count(words) == 10]
PAD = pads[6]
DECODE = np.full(LOW_MASK + 1, -1, dtype=np.int32)
DECODE[CODEBOOK] = np.arange(len(CODEBOOK)) % PAYLOADS
# From any six-of-twelve pad, swapping k set bits with k clear bits
# produces exactly C(6,k)^2 different legal pads.
WAYS = np.array([comb(6, k)**2 for k in range(7)])
pad_dist = np.bitwise_count(PAD[:, None] ^ PAD)
PAD_NEIGHBORS = [np.nonzero(pad_dist == 2*k)[1].astype(np.uint16).reshape(len(PAD), count)
                 for k, count in enumerate(WAYS)]


def options(payload):
    rank = payload[:, None] + PAYLOADS*np.arange(3)
    return CODEBOOK[np.minimum(rank, len(CODEBOOK)-1)], rank < len(CODEBOOK)


def pad_swaps(distance):
    return np.maximum(FLIPS - distance.astype(int), 0)//2


def write(old, pad_index, payload, following, draws, *, min_pad=0, prefer_pad=False):
    candidates, present = options(payload)
    distance = np.bitwise_count((old[:, None] & LOW_MASK) ^ candidates)
    swaps = pad_swaps(distance)
    legal = present & (distance <= FLIPS-min_pad)
    weights = np.where(legal, WAYS[swaps], 0)
    if following is not None:
        ahead, exists = options(following)
        next_distance = np.bitwise_count(candidates[:, :, None] ^ ahead[:, None, :])
        viable = (exists[:, None, :] & (next_distance <= FLIPS-min_pad)).any(axis=2)
        filtered = weights * viable
        # Still accept the current write if the next one is unavoidably blocked.
        weights = np.where(filtered.any(axis=1)[:, None], filtered, weights)
    if prefer_pad:
        best = np.where(weights > 0, swaps, -1).max(axis=1, keepdims=True)
        weights = np.where(swaps == best, weights, 0)
    cumulative = weights.cumsum(axis=1)
    keep = cumulative[:, -1] > 0
    target = draws[keep, 0] * cumulative[keep, -1]
    choice = (cumulative[keep] <= target[:, None]).sum(axis=1)
    low = candidates[keep, choice]
    k = swaps[keep, choice]
    new_pad = np.empty(len(low), np.uint16)
    for count in np.unique(k):
        mask = k == count
        pool = PAD_NEIGHBORS[count]
        take = (draws[keep, 1][mask]*pool.shape[1]).astype(int)
        new_pad[mask] = pool[pad_index[keep][mask], take]
    new = low | (PAD[new_pad] << 20)
    flips = old[keep] ^ new
    assert np.all(np.bitwise_count(new)==16) and np.all(np.bitwise_count(flips)==FLIPS)
    assert np.array_equal(DECODE[new & LOW_MASK], payload[keep])
    return keep, new, new_pad, flips


def run(streams, horizon, seed):
    rng = np.random.default_rng(seed)
    payload = rng.integers(PAYLOADS, size=streams)
    pad = rng.integers(len(PAD), size=streams)
    initial = code[payload] | (PAD[pad]<<20)
    payload = rng.integers(PAYLOADS, size=streams)
    names = ('greedy', 'lookahead')
    live = {name: (np.arange(streams), initial, pad) for name in names}
    lengths = {name: np.zeros(streams, int) for name in names}
    bit_counts = {name: np.zeros(32, np.int64) for name in names}
    first_counts = {name: np.zeros(32, np.int64) for name in names}
    for t in range(horizon):
        following = rng.integers(PAYLOADS, size=streams)
        draws = rng.random((streams, 2))
        for name in names:
            ids, old, old_pad = live[name]
            ahead = following[ids] if name=='lookahead' and t+1<horizon else None
            keep, new, new_pad, flips = write(old, old_pad, payload[ids], ahead, draws[ids])
            ids = ids[keep]
            lengths[name][ids] += 1
            counts = np.array([np.count_nonzero(flips & np.uint32(1 << j)) for j in range(32)])
            bit_counts[name] += counts
            if t==0:
                first_counts[name] = counts
            live[name] = ids, new, new_pad
        payload = following
        if all(len(x[0])==0 for x in live.values()):
            break
    a,b = (lengths[name] for name in names)
    assert np.array_equal(a>0, b>0)
    diff = b-a
    data = {}
    for name in names:
        values = lengths[name]
        assert bit_counts[name].sum() == FLIPS*values.sum()
        data[name] = dict(mean=float(values.mean()), median=float(np.median(values)),
                          max=int(values.max()), capped=int((values==horizon).sum()),
                          accepted=int(values.sum()), reach=[int((values>=n).sum()) for n in range(1,horizon+1)],
                          bit_rates=(bit_counts[name]/values.sum()).tolist(),
                          first_write_bit_rates=(first_counts[name]/(values>0).sum()).tolist())
    delta = float(diff.mean())
    margin = 1.96*diff.std(ddof=1)/np.sqrt(streams)
    return dict(streams=streams,horizon=horizon,seed=seed,flips=FLIPS, methods=data,
                paired_gain=delta,paired_ci95=[delta-margin,delta+margin],
                longer=int((diff>0).sum()),shorter=int((diff<0).sum()),tied=int((diff==0).sum()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--streams',type=int,default=100000)
    parser.add_argument('--horizon',type=int,default=128)
    parser.add_argument('--seed',type=int,default=7342)
    args=parser.parse_args()
    if args.streams<2 or args.horizon<1:
        parser.error('need at least two streams and one write')
    print(json.dumps(run(args.streams,args.horizon,args.seed), indent=2))
