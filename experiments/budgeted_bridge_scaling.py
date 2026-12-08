"""Measure two-ring classical simulation under a process memory and wall-time budget."""
import argparse
import json
import math
import os
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from compose_bridge_terms import cross, evolve

BRIDGES = 6
LOSS = 1e-4
MIB = 1024**2
MEMORY = 768 * MIB
DEADLINE = 10
POLICIES = {"eager": 1, "defer8": 8, "defer32": 32}
WIDTHS = (16, 20, 24, 32, 34)
FAMILIES = ("repeated", "spreading")
PILOT = 751
HELD_OUT = (812, 918, 1037)


def circuit(n, family, seed, depth=BRIDGES, pair_order=None):
    rng = np.random.default_rng(seed)
    half = n // 2
    def local():
        return ([("z", (1 << i) | (1 << ((i+1) % half)), rng.uniform(.2, 1.2))
                 for i in range(half)] +
                [("x", 1 << i, rng.uniform(.2, 1.2)) for i in range(half)])
    prep = local(), local()
    left, right = rng.permutation(half), rng.permutation(half)
    gates = []
    for t in range(depth):
        index = pair_order[t] if pair_order is not None else (t % half if family == "spreading" else 0)
        a = int(left[index])
        b = int(right[index])
        gates.append((a, b, rng.uniform(.35, 1.15), rng.uniform(.35, 1.15)))
    return prep, gates


def dense_gate(v, kind, mask, angle):
    c, s = math.cos(angle), -1j * math.sin(angle)
    for start in range(0, len(v), 65536):
        addr = np.arange(start, min(len(v), start+65536), dtype=np.int64)
        if kind == "z":
            parity = (np.bitwise_count(addr & mask) % 2).astype(int)
            v[addr] *= c + s*(1-2*parity)
        else:
            lo = addr[(addr & mask) == 0]
            hi = lo ^ mask
            old, other = v[lo], v[hi]
            v[lo], v[hi] = c*old+s*other, c*other+s*old


def between(previous, current):
    # Mix the previously touched qubits and couple successive right endpoints.
    a, b = previous[:2]
    other = current[1]
    right = [("x", 1 << b, .27)]
    if other != b:
        right.append(("z", (1 << b) | (1 << other), .43))
    return [("x", 1 << a, .31)], right


def dense(n, prep, gates):
    v = np.full(1 << n, 2.0**(-n/2), dtype=complex)
    for shift, ops in zip((0, n//2), prep):
        for k, mask, angle in ops:
            dense_gate(v, k, mask << shift, angle)
    for i, (a,b,theta,phi) in enumerate(gates):
        if i:
            for shift, ops in zip((0, n//2), between(gates[i-1], gates[i])):
                for kind, bits, angle in ops:
                    dense_gate(v, kind, bits << shift, angle)
        mask = (1 << a) | (1 << (b+n//2))
        dense_gate(v, "z", mask, theta)
        dense_gate(v, "x", 1 << (b+n//2), phi)
        dense_gate(v, "z", mask, -theta)
    return v


def factors(n, prep, gates, threshold):
    rows = 1 << (n//2)
    plus = np.full((rows, 1), rows**-.5, dtype=complex)
    left, right = (evolve(plus, ops) for ops in prep)
    ranks, losses = [], []
    compressions = 0
    for t, gate in enumerate(gates, 1):
        raw = left.shape[1]*2
        # Budget a conservative eight tall complex arrays plus interpreter overhead.
        # The separate container limit is authoritative for all native allocations.
        if 80*MIB + 8*rows*raw*16 > MEMORY:
            return None, dict(status="workspace estimate exceeds budget", stopped_at=t,
                              completed_terms=ranks)
        if t > 1:
            ops = between(gates[t-2], gate)
            left, right = evolve(left, ops[0]), evolve(right, ops[1])
        left, right = cross(left, right, *gate)
        if raw >= threshold or t == len(gates):
            ql, rl = np.linalg.qr(left, mode="reduced")
            qr, rr = np.linalg.qr(right, mode="reduced")
            u, s, vh = np.linalg.svd(rl @ rr.T, full_matrices=False)
            powers = s*s
            total = powers.sum()
            rank = min(len(s), 1 + np.searchsorted(np.cumsum(powers), (1-LOSS)*total))
            loss = powers[rank:].sum() / total
            assert loss <= LOSS + 1e-12
            left = (ql @ u[:, :rank]) * (s[:rank] / np.linalg.norm(s[:rank]))
            right = qr @ vh[:rank].T
            del ql, qr
            losses.append(float(loss))
            compressions += 1
        ranks.append(left.shape[1])
    angle = sum(math.asin(math.sqrt(e)) for e in losses)
    return (left, right), dict(status="ok", stored_terms=ranks, compressions=compressions,
                               fidelity_floor=math.cos(angle)**2)


def x_readout(columns, bit, weights):
    blocks = columns.reshape(-1, 2, 1 << bit, columns.shape[1])
    overlap = sum(np.einsum("ikr,ikr->r", a[:, 0], a[:, 1])
                  for a in (blocks.real, blocks.imag))
    return float(2 * overlap @ weights)


def factor_x(left, right, bit):
    weights = sum(np.einsum("ij,ij->j", a, a) for a in (left.real, left.imag))
    return x_readout(right, bit, weights)


def run_case(n, family, seed, policy, verify=False):
    prep, gates = circuit(n, family, seed)
    start = perf_counter()
    if policy == "dense":
        if 16 * 2**n > MEMORY:
            return dict(status="dense vector exceeds budget")
        v = dense(n, prep, gates)
        x = x_readout(v[:, None], n//2 + gates[-1][1], np.ones(1))
        out = dict(status="ok", fidelity_floor=1.0)
    else:
        pair, out = factors(n, prep, gates, POLICIES[policy])
        if pair is None:
            return out
        left, right = pair
        x = factor_x(left, right, gates[-1][1])
    out.update(seconds=perf_counter()-start, peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
               endpoint_x=x)
    if verify and policy != "dense":
        v = dense(n, prep, gates)
        approx = (right @ left.T).ravel()
        f = abs(np.vdot(v, approx))**2/(np.vdot(v,v).real*np.vdot(approx,approx).real)
        assert f >= out["fidelity_floor"] - 1e-10
        out["verified_fidelity"] = float(f)
    return out


def measure(n, family, seed, policy):
    args = [sys.executable, __file__, "--case", str(n), family, str(seed), policy]
    if n == 16:
        args.append("--verify")
    try:
        run = subprocess.run(args, capture_output=True, timeout=DEADLINE, check=True, text=True)
        return json.loads(run.stdout)
    except subprocess.TimeoutExpired:
        return dict(status="deadline")
    except subprocess.CalledProcessError as exc:
        if exc.returncode == -9:
            return dict(status="killed")
        raise RuntimeError(exc.stderr) from exc


def sweep():
    limitfile = Path("/sys/fs/cgroup/memory.max")
    if not limitfile.exists():
        limitfile = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    assert int(limitfile.read_text()) == MEMORY
    results = []
    for n in WIDTHS:
        for family in FAMILIES:
            # Fit one choice per workload class using timings on a separate pilot.
            pilots = {p: measure(n, family, PILOT, p) for p in (*POLICIES, "dense")}
            valid = [p for p, r in pilots.items() if r["status"] == "ok"]
            selected = min(valid, key=lambda p: pilots[p]["seconds"]) if valid else None
            held = {}
            for seed in HELD_OUT:
                order = np.random.default_rng(seed+n).permutation(list(pilots))
                held[str(seed)] = {p: measure(n, family, seed, p) for p in order}
            results.append(dict(qubits=n, family=family, pilot=pilots, selected=selected, held=held))
            print(n, family, selected, file=sys.stderr, flush=True)
    return dict(memory_mib=MEMORY//MIB, deadline_seconds=DEADLINE, bridges=BRIDGES,
                threads=os.environ.get("OPENBLAS_NUM_THREADS"), pilot_seed=PILOT,
                held_seeds=HELD_OUT, max_loss_per_compression=LOSS, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", nargs=4)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.case:
        n, family, seed, policy = args.case
        result = run_case(int(n), family, int(seed), policy, args.verify)
    else:
        result = sweep()
    print(json.dumps(result, indent=2))
