"""Bound tall QR workspace by regenerating paired bridge factors one row tile at a time."""
import json
import math
import resource
import sys
from time import perf_counter

import numpy as np

from budgeted_bridge_scaling import (FAMILIES, HELD_OUT, LOSS, MIB, PILOT, between,
                                     circuit, dense, evolve, factor_x)

TILE = 2048


def tile(v, rows, gate, side):
    a, b, theta, phi = gate
    src = v[rows]
    if side == "left":
        signs = 1 - 2*((rows >> a) & 1)
        return np.column_stack((src, src*signs[:, None]))
    xr = v[rows ^ (1 << b)]
    signs = 1 - 2*((rows >> b) & 1)
    return np.column_stack((math.cos(phi)*src - 1j*math.sin(phi)*math.cos(2*theta)*xr,
                            math.sin(phi)*math.sin(2*theta)*signs[:, None]*xr))


def tree(v, gate, side, spans):
    # Stacking the local triangular factors retains the global inner products.
    rs = [np.linalg.qr(tile(v, rows, gate, side), mode="r") for rows in spans]
    return np.linalg.qr(np.vstack(rs), mode="reduced")


def project(v, gate, side, spans, upper, retained):
    rows_per_r = min(len(spans[0]), 2*v.shape[1])
    transforms = (upper @ retained).reshape(len(spans), rows_per_r, -1)
    out = np.empty((len(v), retained.shape[1]), dtype=complex)
    for rows, transform in zip(spans, transforms):
        q, _ = np.linalg.qr(tile(v, rows, gate, side), mode="reduced")
        out[rows] = q @ transform
    return out


def run(n, family, seed, verify):
    prep, gates = circuit(n, family, seed)
    return run_gates(n, prep, gates, verify)


def run_gates(n, prep, gates, verify, guard=None, progress=None, loss_limit=LOSS):
    start = perf_counter()
    rows = 1 << (n//2)
    # Exercise the full tree against the dense vector even at the validation width.
    tile_size = 64 if verify else TILE
    spans = np.array_split(np.arange(rows), max(1, rows // tile_size))
    plus = np.full((rows, 1), rows**-.5, dtype=complex)
    left, right = (evolve(plus, ops) for ops in prep)
    ranks, losses = [], []
    for t, gate in enumerate(gates):
        if guard and not guard(rows, left.shape[1]):
            return dict(status="workspace estimate", first_unfinished=t+1, stored_terms=ranks)
        if progress:
            progress(t+1)
        if t:
            ops = between(gates[t-1], gate)
            left, right = evolve(left, ops[0]), evolve(right, ops[1])
        ql, rl = tree(left, gate, "left", spans)
        qr, rr = tree(right, gate, "right", spans)
        u, s, vh = np.linalg.svd(rl @ rr.T, full_matrices=False)
        power = s*s
        k = min(len(s), np.searchsorted(np.cumsum(power), power.sum()*(1-loss_limit)) + 1)
        loss = float(power[k:].sum()/power.sum())
        assert loss <= loss_limit+1e-12
        losses.append(loss)
        ranks.append(int(k))
        left = project(left, gate, "left", spans, ql, u[:, :k]*(s[:k]/np.linalg.norm(s[:k])))
        right = project(right, gate, "right", spans, qr, vh[:k].T)
    x = factor_x(left, right, gates[-1][1])
    floor = math.cos(sum(math.asin(math.sqrt(e)) for e in losses))**2
    result = dict(status="ok", seconds=perf_counter()-start, stored_terms=ranks, endpoint_x=x, tile=tile_size,
                  peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, fidelity_floor=floor)
    if verify:
        target = dense(n, prep, gates)
        approx = (right @ left.T).ravel()
        f = abs(np.vdot(target, approx))**2/(np.vdot(target,target).real*np.vdot(approx,approx).real)
        assert f >= floor-1e-10
        result["verified_fidelity"] = float(f)
    return result


if __name__ == "__main__":
    from budgeted_bridge_scaling import DEADLINE, MEMORY
    import subprocess
    from pathlib import Path
    if len(sys.argv) > 1:
        _, n, family, seed = sys.argv
        print(json.dumps(run(int(n), family, int(seed), int(n) == 16)))
    else:
        assert int(Path("/sys/fs/cgroup/memory.max").read_text()) == MEMORY
        results = []
        for n in (16, 32, 34):
            for family in FAMILIES:
                cases = {}
                for seed in (PILOT, *HELD_OUT):
                    try:
                        proc = subprocess.run([sys.executable, __file__, str(n), family, str(seed)],
                                              capture_output=True, text=True, timeout=DEADLINE, check=True)
                        cases[seed] = json.loads(proc.stdout)
                    except subprocess.TimeoutExpired:
                        cases[seed] = dict(status="deadline")
                results.append(dict(qubits=n, family=family, cases=cases))
                print(n, family, file=sys.stderr, flush=True)
        print(json.dumps(dict(tile=TILE, deadline_seconds=DEADLINE, memory_mib=MEMORY//MIB,
                              results=results), indent=2))
