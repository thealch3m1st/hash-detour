"""Benchmark fully connected groups of mutually exclusive vertices with cross-group conflicts."""
import ctypes
import hashlib
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
import triton

from hybrid_gpu import HybridCircuit
from sparse_cpu import feasible_basis, sparse_evolve, REPLAY_SEED

CASES = [(8, 8, .77, 512, 681), (4, 64, .71, 512, 682), (4, 128, .31, 1024, 683), (4, 256, .21, 2048, 684)]


def basis(groups, width, compatibility, seed):
    """Digit 0 means vacant, digits 1..width identify vertices in one clique."""
    rng = np.random.default_rng(seed)
    radix = width + 1
    weights = rng.integers(1, 6, (groups, radix), dtype=np.int16)
    weights[:, 0] = 0
    tables = {}
    edges = groups * width * (width-1) // 2
    keys = np.zeros(1, dtype=np.int64)
    for group in range(groups):
        previous = []
        for older in range(group):
            table = np.ones((radix, radix), dtype=bool)
            table[1:, 1:] = rng.random((width, width)) < compatibility
            edges += int((~table).sum())
            tables[older, group] = table
            previous.append((keys // radix**older % radix, table))
        pieces = [keys]
        for digit in range(1, radix):
            allowed = np.ones(len(keys), dtype=bool)
            for digits, table in previous:
                allowed &= table[digits, digit]
            pieces.append(keys[allowed] + digit * radix**group)
        keys = np.concatenate(pieces)
    values = np.zeros(len(keys), np.int16)
    pairs = []
    for g in range(groups):
        digits = keys // radix**g % radix
        values += weights[g, digits]
        for d in range(1, radix):
            right = np.flatnonzero(digits == d)
            left_keys = keys[right] - d * radix**g
            left = np.searchsorted(keys, left_keys)
            assert np.array_equal(keys[left], left_keys)
            pairs.append((left.astype(np.int32), right.astype(np.int32)))
    return keys, values, pairs, weights, tables, edges


def check_basis():
    groups, width = 3, 4
    keys, values, pairs, weights, tables, _ = basis(groups, width, .65, 9)
    n = groups * width
    neighbors = [0] * n
    for b in range(n):
        for a in range(b):
            g, h = a//width, b//width
            if g == h or not tables[g,h][a%width+1, b%width+1]:
                neighbors[a] |= 1 << b
                neighbors[b] |= 1 << a
    physical, physical_pairs = feasible_basis(neighbors)
    bits = np.zeros(len(keys), np.int64)
    for g in range(groups):
        digit = keys // (width+1)**g % (width+1)
        occupied = digit != 0
        bits[occupied] |= 1 << (g*width + digit[occupied] - 1)
    assert np.array_equal(bits, physical)
    assert np.array_equal(values, sum(weights[q//width,q%width+1]*((bits>>q)&1) for q in range(n)))
    for got, expected in zip(pairs, physical_pairs):
        assert all(np.array_equal(a,b) for a,b in zip(got, expected))


def cpu_reference(values, pairs, layers):
    kernel = ctypes.CDLL(str(Path(__file__).with_name("wide_reference.so"))).evolve_wide
    kernel.restype = None
    kernel.argtypes = [ctypes.c_int]*3 + [ctypes.c_void_p]*5
    packed = np.concatenate([np.column_stack(pair) for pair in pairs])
    offsets = np.cumsum([0] + [len(left) for left, _ in pairs], dtype=np.int64)
    angles = np.ascontiguousarray(layers, dtype=np.int32)
    amp = np.zeros(len(values), dtype=np.complex128)
    amp[0] = 1
    start = perf_counter()
    kernel(len(values), len(pairs), len(layers), *(x.ctypes.data for x in (values, packed, offsets, angles, amp)))
    return amp, perf_counter()-start


def run(groups, width, compatibility, depth, seed):
    start = perf_counter()
    n = groups * width
    keys, values, pairs, weights, tables, edges = basis(groups, width, compatibility, seed)
    basis_s = perf_counter()-start
    print(n, "qubits:", len(keys), "feasible", flush=True, file=sys.stderr)
    layers = [(1+3*i//depth, 8-7*i//(depth-1)) for i in range(depth)]
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    sim = HybridCircuit(values, pairs, layers)
    torch.cuda.synchronize()
    prepare_s = perf_counter()-start
    def evolve():
        seeds = np.random.default_rng(REPLAY_SEED).integers(1, 2**31, size=n*depth, dtype=np.int64)
        return sim.run(), seeds
    actual, seeds = evolve()
    first_s = perf_counter()-start
    durations = []
    for _ in range(3):
        start = perf_counter()
        current, logged = evolve()
        durations.append(perf_counter()-start)
        assert np.array_equal(actual, current) and np.array_equal(logged, seeds)
    print(n, "GPU median", median(durations), "running full CPU reference", file=sys.stderr, flush=True)
    peak = torch.cuda.max_memory_allocated()-before
    # Exercise the reference against NumPy before using its full-depth result.
    expected_prefix, _ = cpu_reference(values, pairs, layers[:2])
    prefix = sparse_evolve(values, pairs, layers[:2])
    assert np.max(abs(expected_prefix-prefix)) < 1e-12
    expected, cpu_s = cpu_reference(values, pairs, layers)
    error = float(np.max(np.abs(expected-actual)))
    probabilities = abs(actual)**2
    norm_error = float(abs(probabilities.sum()-1))
    assert error < 1e-10 and norm_error < 1e-9
    print(n, "CPU", round(cpu_s, 3), "max error", error, file=sys.stderr, flush=True)
    return dict(qubits=n, groups=groups, width=width, compatibility=compatibility, seed=seed, depth=depth,
                edges=edges, feasible=len(keys), mixer_gates=n*depth,
                pair_rotations=int(sum(len(a) for a,b in pairs)*depth),
                optimum=int(values.max()), expected_score=float(values @ probabilities),
                optimum_probability=float(probabilities[values==values.max()].sum()),
                basis_seconds=basis_s, prepare_seconds=prepare_s, first_seconds=first_s,
                hybrid_seconds=durations, hybrid_median=median(durations), cpu_evolve_seconds=cpu_s,
                torch_peak_allocated_bytes=peak, norm_error=norm_error, max_amplitude_error=error,
                nonzero_amplitudes=int(np.count_nonzero(actual)), seed_log_sha256=hashlib.sha256(seeds.tobytes()).hexdigest())


if __name__ == "__main__":
    check_basis()
    selected = {int(n) for n in sys.argv[1:]}
    results = [run(*case) for case in CASES if not selected or case[0]*case[1] in selected]
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, numpy=np.__version__,
                          triton=triton.__version__, replay_seed=REPLAY_SEED, cases=results), indent=2))
