"""Measure exact eight-toggle encodings on paired payload streams."""
import json
import numpy as np
from switching_traces import code, PAD, LOW_MASK, WAYS, options, pad_swaps, write

COUNT, HORIZON, SEED = 8192, 64, 7343
POLICIES = [('baseline', 0, False), ('prefer padding', 0, True),
            ('require 2', 2, True), ('require 4', 4, True)]

def streams(name, rng):
    x = rng.integers(65536, size=COUNT)
    data = [x]
    for _ in range(HORIZON):
        noise = rng.integers(256, size=COUNT)
        if name == 'uniform':
            x = rng.integers(65536, size=COUNT)
        elif name == 'counter':
            x = (x+1) & 65535
        elif name == 'random walk':
            x = (x+np.where(noise&1, 1, -1)) & 65535
        elif name == 'CRC-16':
            x = x ^ (noise<<8)
            for _ in range(8):
                x = ((x<<1) ^ np.where(x&32768, 0x1021, 0)) & 65535
        data.append(x)
    return np.asarray(data)

def bench(name, seed):
    payload = streams(name, np.random.default_rng(seed))
    rows = {}
    for policy, floor, prefer in POLICIES:
        rng = np.random.default_rng(SEED)
        indices = np.arange(COUNT)
        pi = rng.integers(len(PAD), size=COUNT)
        old = code[payload[0]] | (PAD[pi]<<20)
        streak = np.zeros(COUNT,int)
        hist = np.zeros(9,int)
        for t in range(1,HORIZON+1):
            if not len(indices):
                break
            draws = rng.random((COUNT,2))[indices]
            target = payload[t,indices]
            ahead = payload[t+1,indices] if t<HORIZON else None
            keep, old, pi, flips = write(old, pi, target, ahead, draws, min_pad=floor, prefer_pad=prefer)
            indices = indices[keep]
            streak[indices] += 1
            pad_flips = np.bitwise_count(flips>>20)
            assert np.all(pad_flips>=floor)
            hist += np.bincount(pad_flips,minlength=9)
        rows[policy]=dict(mean_streak=float(streak.mean()),mean_pad=float(np.average(np.arange(9),weights=hist)),
                          completed=int((streak==HORIZON).sum()),accepted=int(streak.sum()),padding_hist=hist.tolist())
        if policy=='baseline':
            baseline=streak.copy()
        delta=streak-baseline
        rows[policy]['paired_streak_difference']=float(delta.mean())
        rows[policy]['paired_standard_error']=float(delta.std(ddof=1)/np.sqrt(COUNT))
    # All first writes, prior to any lookahead filtering or padding preference.
    candidates, present = options(payload[1])
    distance=np.bitwise_count(code[payload[0],None]^candidates)
    counts=np.where(present & (distance<=8), WAYS[pad_swaps(distance)],0).sum(1)
    return dict(policies=rows, first_write_feasible=float((counts>0).mean()),
                mean_log2_choices_given_feasible=float(np.log2(counts[counts>0]).mean()))
if __name__=='__main__':
    print(json.dumps(dict(streams=COUNT,horizon=HORIZON,seed=SEED,
                          workloads={name:bench(name,SEED+i) for i,name in enumerate(
                              ['uniform','counter','random walk','CRC-16'])}),indent=2))
