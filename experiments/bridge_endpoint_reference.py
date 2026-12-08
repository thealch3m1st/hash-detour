"""Exact right-endpoint readout from reduced ring states on the active qubits."""
import json
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from budgeted_bridge_scaling import (DEADLINE, FAMILIES, HELD_OUT, MEMORY, PILOT, between,
                                     circuit, dense, evolve, x_readout)


def reduced(plus, ops, active, diagonal=False):
    n = len(plus).bit_length()-1
    psi = evolve(plus, ops).reshape((2,)*n)
    # Ascending position in active is the little-endian bit of the reduced basis.
    kept = [n-1-q for q in reversed(active)]
    order = [axis for axis in range(n) if axis not in kept] + kept
    m = psi.transpose(order).reshape(-1, 1 << len(active))
    if diagonal:
        return sum(np.einsum("ij,ij->j", v, v) for v in (m.real, m.imag))
    rho = m.T @ m.conj()
    s, u = np.linalg.eigh(rho)
    assert s.min() > -1e-10
    return u * np.sqrt(np.maximum(s, 0))


def read_amplitudes(v, bit):
    return x_readout(v, bit, np.ones(v.shape[1]))


def compute(n, family, seed):
    prep, gates = circuit(n, family, seed)
    return compute_gates(n, family, prep, gates)


def compute_gates(n, family, prep, gates):
    start = perf_counter()
    plus = np.full((1 << (n//2), 1), 2**(-n/4), dtype=complex)
    aa, bb = [list(dict.fromkeys(g[i] for g in gates)) for i in (0,1)]
    right = reduced(plus, prep[1], bb)
    if family == "repeated":
        # Only one qubit from each ring ever interacts after preparation.
        left = reduced(plus, prep[0], aa)
        v = np.kron(right, left)
        for t, (_, _, theta, phi) in enumerate(gates):
            if t:
                op_l, op_r = between(gates[t-1], gates[t])
                v = evolve(v, [("x", 1, op_l[0][2]), ("x", 2, op_r[0][2])])
            v = evolve(v, [("z", 3, theta), ("x", 2, phi), ("z", 3, -theta)])
        x = read_amplitudes(v, 1)
    else:
        # Every left endpoint controls exactly one gate in the Z basis. Its later
        # local X can be moved to the end and traced out of the right readout.
        assert len(aa) == len(bb) == len(gates)
        prob = reduced(plus, prep[0], aa, diagonal=True)
        x = 0.
        for bits, p in enumerate(prob):
            v = right
            for t, (_, _, theta, phi) in enumerate(gates):
                if t:
                    _, ops = between(gates[t-1], gates[t])
                    v = evolve(v, [("x", 1 << (t-1), ops[0][2]),
                                   ("z", (1 << t)|(1 << (t-1)), ops[1][2])])
                sign = 1-2*((bits >> t) & 1)
                v = evolve(v, [("z", 1 << t, sign*theta), ("x", 1 << t, phi),
                               ("z", 1 << t, -sign*theta)])
            x += p * read_amplitudes(v, len(bb)-1)
    result = dict(status="ok", endpoint_x=float(x), seconds=perf_counter()-start,
                  peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    if n == 16:
        ref = dense(n, prep, gates)
        truth = read_amplitudes(ref[:, None], n//2 + gates[-1][1])
        result["dense_readout_error"] = abs(x-truth)
        assert abs(x-truth) < 1e-10
    return result


if __name__ == "__main__":
    if len(sys.argv)>1:
        _, n, family, seed = sys.argv
        print(json.dumps(compute(int(n), family, int(seed))))
    else:
        assert int(Path("/sys/fs/cgroup/memory.max").read_text()) == MEMORY
        rows = []
        for n in (16, 32, 34):
            for family in FAMILIES:
                cases = {}
                for seed in (PILOT, *HELD_OUT):
                    try:
                        child = subprocess.run([sys.executable, __file__, str(n), family, str(seed)],
                                               capture_output=True, text=True, timeout=DEADLINE, check=True)
                        cases[seed] = json.loads(child.stdout)
                    except subprocess.TimeoutExpired:
                        cases[seed] = dict(status="deadline")
                rows.append(dict(qubits=n, family=family, cases=cases))
        print(json.dumps(dict(results=rows, output="Pauli X on the last right endpoint only"), indent=2))
