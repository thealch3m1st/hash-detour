"""Run with Python 3.12. Deterministic, single-block SHA-256 disturbance study."""
import hashlib
import random
import struct
from math import isqrt
from statistics import mean

MASK = 2**32 - 1
PRIMES = [n for n in range(2, 312) if all(n % d for d in range(2, isqrt(n) + 1))]
IV = tuple(isqrt(p << 64) & MASK for p in PRIMES[:8])


def cube_root(n):
    lo, hi = 0, 1 << 36
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if mid**3 <= n:
            lo = mid
        else:
            hi = mid
    return lo


K = [cube_root(p << 96) & MASK for p in PRIMES[:64]]


def rotate(x, k):
    return (x >> k) | ((x << (32 - k)) & MASK)


def trace(message):
    assert len(message) == 32
    words = list(struct.unpack(">16I", message + b'\x80' + bytes(23) + (256).to_bytes(8, 'big')))
    for i in range(16, 64):
        x, y = words[i - 15], words[i - 2]
        s0 = rotate(x, 7) ^ rotate(x, 18) ^ (x >> 3)
        s1 = rotate(y, 17) ^ rotate(y, 19) ^ (y >> 10)
        words.append((words[i - 16] + s0 + words[i - 7] + s1) & MASK)
    state = IV
    states = []
    for k, w in zip(K, words):
        a, b, c, d, e, f, g, h = state
        t1 = h + (rotate(e, 6) ^ rotate(e, 11) ^ rotate(e, 25)) + ((e & f) ^ (~e & g)) + k + w
        t2 = (rotate(a, 2) ^ rotate(a, 13) ^ rotate(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))
        state = ((t1 + t2) & MASK, a, b, c, (d + t1) & MASK, e, f, g)
        states.append(int.from_bytes(struct.pack(">8I", *state), 'big'))
    digest = struct.pack(">8I", *((x + y) & MASK for x, y in zip(state, IV)))
    assert digest == hashlib.sha256(message).digest()
    return states


def study():
    rng = random.Random(20261206)
    rounds = [1, 2, 4, 8, 16, 32, 64]
    results = {}
    for _ in range(512):
        msg = rng.randbytes(32)
        base = trace(msg)
        start = rng.randrange(29)
        for label, bits in [('one', [rng.randrange(32)]), ('adjacent', range(start, start + 4)),
                            ('scattered', rng.sample(range(32), 4))]:
            mask = sum(1 << (255 - b) for b in bits)
            other = trace((int.from_bytes(msg, 'big') ^ mask).to_bytes(32, 'big'))
            for r in rounds:
                flips = (base[r - 1] ^ other[r - 1]).bit_count()
                results.setdefault((label, r), []).append(1 - flips / 128)
    for r in rounds:
        print(r, *(round(mean(results[label, r]), 4) for label in ('one', 'adjacent', 'scattered')))


if __name__ == '__main__':
    study()
