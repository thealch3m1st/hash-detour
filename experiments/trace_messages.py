"""Enumerative coding of a second message in an exact-eight-toggle physical trace."""
from functools import lru_cache
from math import comb

from switching_traces import CODEBOOK, DECODE, LOW_MASK, PAD, PAYLOADS

PAD_VALUES = tuple(map(int, PAD))
PAD_SET = frozenset(PAD_VALUES)
COUNT = tuple(comb(6, k)**2 for k in range(7))


@lru_cache(maxsize=65536)
def codes(payload):
    return tuple(int(x) for x in CODEBOOK[payload::PAYLOADS])


@lru_cache(maxsize=65536)
def branches(old_low, target):
    result = []
    for low in codes(target):
        h = (old_low ^ low).bit_count()
        if h <= 8:
            k = (8-h)//2
            result.append((low, k, COUNT[k]))
    return tuple(result)


@lru_cache(maxsize=4620)
def pad_choices(old_pad, k):
    return tuple(p for p in PAD_VALUES if (p ^ old_pad).bit_count() == 2*k)


def read_word(word):
    if not 0 <= word < 1<<32 or word >> 20 not in PAD_SET:
        raise ValueError("Invalid physical register")
    payload = int(DECODE[word & LOW_MASK])
    if payload < 0:
        raise ValueError("Invalid codeword")
    return payload


def suffix_counts(primary, initial):
    """Each entry counts complete continuations for any one current six-one pad."""
    if not primary or read_word(initial)!=primary[0] or any(not 0<=p<PAYLOADS for p in primary):
        raise ValueError("Invalid primary sequence or starting word")
    tail = [{low:1 for low in codes(primary[-1])}]
    for i in range(len(primary)-2, -1, -1):
        following = tail[-1]
        tail.append({prev:sum(m*following[low] for low,_,m in branches(prev,primary[i+1]))
                     for prev in codes(primary[i])})
    tail.reverse()
    return tail


def encode(primary, initial, side):
    tails = suffix_counts(primary,initial)
    total = tails[0][initial & LOW_MASK]
    if not total:
        raise ValueError("Primary stream has no complete trace")
    bits = total.bit_length()-1
    if not 0 <= side < 1<<bits:
        raise ValueError("Side message exceeds capacity")
    trace = [initial]
    rank = side
    for t,payload in enumerate(primary[1:],1):
        old = trace[-1]
        for low,k,m in branches(old & LOW_MASK,payload):
            count = tails[t][low]
            if rank >= count*m:
                rank -= count*m
                continue
            pad_index,rank = divmod(rank,count)
            pad = pad_choices(old >> 20,k)[pad_index]
            trace.append((pad<<20)|low)
            break
    assert len(trace)==len(primary) and rank==0
    return trace


def decode(trace):
    """Receiver gets only ordered register snapshots including the initial word."""
    primary = tuple(map(read_word,trace))
    tails = suffix_counts(primary,trace[0])
    total = tails[0][trace[0] & LOW_MASK]
    rank = 0
    for t,(old,new) in enumerate(zip(trace,trace[1:]),1):
        if (old^new).bit_count()!=8:
            raise ValueError("Expected eight flips")
        for low,k,m in branches(old & LOW_MASK,primary[t]):
            count = tails[t][low]
            if low == new & LOW_MASK:
                rank += pad_choices(old >> 20,k).index(new >> 20)*count
                break
            rank += m*count
    bits = total.bit_length()-1
    if rank>=1<<bits:
        raise ValueError("Physical path outside the fixed-width message code")
    return primary,rank,bits
