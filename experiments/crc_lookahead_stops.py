"""Replay the longest CRC prefixes and enumerate every alternative low-word path."""
import json

import numpy as np

from streaming_side_bits import H, LOW_MASK, N, SEED, WIDTH, run


def trace_stop(i, frames, states, source, opts, length, side_bits):
    frontier = {int(frames[0, i]) & LOW_MASK}
    final = None
    exact_length = 0
    for t in range(1, H + 1):
        words, present = opts[t]
        targets = list(map(int, words[i, present[i]]))
        distances = {old: [(old ^ new).bit_count() for new in targets]
                     for old in sorted(frontier)}
        if t == length + 1:
            old = int(frames[length, i]) & LOW_MASK
            assert min(distances[old]) > 8
            final = dict(write=t, byte=f'{source[t-1,i]:02x}',
                         crc_before=f'{states[t-1,i]:04x}', crc_after=f'{states[t,i]:04x}',
                         chosen_low=f'{old:05x}', targets=[f'{v:05x}' for v in targets],
                         distances_from_chosen=distances[old],
                         reachable_distances={f'{k:05x}': v for k,v in distances.items()})
        frontier = {new for j,new in enumerate(targets)
                    if any(row[j] <= 8 for row in distances.values())}
        if not frontier:
            break
        exact_length = t
    assert exact_length >= length
    tail = []
    for t in range(max(1, length-3), length+1):
        a,b=map(int,frames[t-1:t+1,i])
        low_flips=((a^b)&LOW_MASK).bit_count()
        tail.append(dict(write=t,byte=f'{source[t-1,i]:02x}',low=f'{b&LOW_MASK:05x}',
                         low_flips=low_flips,side_bits=int(WIDTH[(8-low_flips)//2])))
    return dict(stream=i,writes=length,side_bits=side_bits,accepted_tail=tail,
                stopped_at=final,exact_longest_from_start=exact_length)


def inspect_run(ahead, frames, states, source, opts, lengths, offsets):
    # Retain the top five plus all ties for the maximum.
    cutoff = int(np.sort(lengths)[-5])
    ids = sorted(np.flatnonzero(lengths >= cutoff), key=lambda i: (-lengths[i], i))
    return dict(past_39=int((lengths>39).sum()),
                longest_traces=[trace_stop(int(i), frames, states, source, opts,
                                           int(lengths[i]), int(offsets[i])) for i in ids])


def compare_winner(i, paths, states, opts):
    # For each representation, work backwards to its exact last reachable write.
    end = {}
    snapshots = []
    for t in range(H, -1, -1):
        words, valid = opts[t]
        current = {int(w): max([t] + [depth for v, depth in end.items()
                                      if (int(w)^v).bit_count() <= 8])
                   for w in words[i, valid[i]]}
        snapshots.append(current)
        end = current
    snapshots.reverse()
    replays = []
    for ahead, (frames,lengths) in paths.items():
        length = int(lengths[i])
        first_loss = None
        for t in range(1, length+1):
            prev = int(frames[t-1,i]) & LOW_MASK
            chosen = int(frames[t,i]) & LOW_MASK
            if snapshots[t][chosen] < snapshots[t-1][prev]:
                first_loss = dict(write=t,crc=f'{states[t,i]:04x}',chosen=f'{chosen:05x}',
                                  alternatives={f'{w:05x}':depth for w,depth in snapshots[t].items()
                                                if (prev^w).bit_count()<=8})
                break
        replays.append(dict(lookahead=ahead,length=length,first_loss_of_depth=first_loss))
    return dict(stream=i,replays=replays)


if __name__ == '__main__':
    # Fix four further cohorts before examining any of the results.
    cohorts = []
    for seed in range(SEED, SEED+5):
        paths = {}
        winners = []
        def inspect(ahead, frames, states, source, opts, lengths, offsets):
            paths[ahead] = (frames,lengths)
            if ahead == 4:
                winners.extend(compare_winner(int(i), paths, states, opts)
                               for i in np.flatnonzero(lengths==lengths.max()))
            return inspect_run(ahead, frames, states, source, opts, lengths, offsets)
        methods = run('crc', (2,3,4), seed=seed, inspect_run=inspect)
        cohorts.append(dict(primary_rng_seed=seed+1, methods=methods, winner_comparisons=winners))
    print(json.dumps(dict(streams_per_cohort=N,horizon=H,side_rng_seed=85194,
                          cohorts=cohorts),indent=2))
