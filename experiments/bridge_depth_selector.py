"""Resource-budget routing for reusable quantum states and single-endpoint requests.

Run in the project's local/math-sha-gpu:1 image with --memory=768m,
--memory-swap=768m, --cpus=1 and OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=1.
From experiments/, run each sweep in sequence:

    python bridge_depth_selector.py train > /tmp/train
    python bridge_depth_selector.py test > /tmp/test
    python bridge_depth_selector.py train spectral > /tmp/train_extra
    python bridge_depth_selector.py test spectral > /tmp/test_extra
    python bridge_depth_selector.py route /tmp/train /tmp/test /tmp/train_extra /tmp/test_extra > /tmp/routes
    python bridge_depth_selector.py long /tmp/routes
    python bridge_depth_selector.py limit /tmp/routes
"""
import json
import math
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from bridge_endpoint_reference import compute_gates
from budgeted_bridge_scaling import (DEADLINE, LOSS, MEMORY, MIB, between, circuit, dense,
                                     evolve, x_readout)
from tiled_bridge_budget import run_gates

METHODS = ("active", "tiled", "endpoint")
TARGET_FIDELITY = .99


def order_for(half, depth, pattern, seed):
    if pattern in ("fresh", "neighbor"):
        return [t % half for t in range(depth)]
    count = int(pattern.removeprefix("loop"))
    rng = np.random.default_rng(25*seed+177)
    # Include every pair, then revisit in an order specific to this circuit.
    return list(range(min(count, depth))) + rng.integers(count, size=max(0, depth-count)).tolist()


def ring_order(half, sites):
    active = [half-1-q for q in reversed(sites)]
    return [a for a in range(half) if a not in active] + active


def core_bytes(n, count):
    active = 1 << count
    env_rank = min(active, 1 << (n//2-count))
    return 16*(active*env_rank)**2


def cut_rank_bound(half, sites):
    # Each matched edge crosses the active/spectator partition. A minimum
    # vertex cover has this same size. Conditioning its Z values separates
    # the preparation's commuting ZZ layer into product terms across the cut.
    sites = set(sites)
    matches = {}
    def augment(q, visited):
        for other in ((q-1) % half, (q+1) % half):
            if other in sites or other in visited:
                continue
            visited.add(other)
            if other not in matches or augment(matches[other], visited):
                matches[other] = q
                return True
        return False
    return 1 << sum(augment(q, set()) for q in sorted(sites))


def core_estimate(n, sites, spectral):
    count = len(sites[0])
    if not spectral:
        return core_bytes(n,count)
    ranks = [cut_rank_bound(n//2, side) for side in sites]
    return 16 * (1 << (2*count)) * math.prod(ranks)


def fits_core(n, sites, spectral):
    # The spectral method updates one core in place with bounded row tiles.
    copies = 1 if spectral else 5
    overhead = 128 if spectral else 70
    return overhead*MIB + copies*core_estimate(n,sites,spectral) + 64*(1 << (n//2)) <= MEMORY


def apply_inplace(amp, kind, mask, angle, control=None):
    # For a bridge, fuse ZZ(theta), X(phi), ZZ(-theta) into one pair update.
    # The two off-diagonal entries have opposite conjugating phases.
    count = len(amp) if kind == "z" else len(amp)//2
    chunk = max(1, (1 << 17)//amp.shape[1])
    c, s = math.cos(angle), -1j*math.sin(angle)
    for start in range(0,count,chunk):
        idx = np.arange(start,min(start+chunk,count))
        if kind == "z":
            signs = 1-2*(np.bitwise_count(idx & mask) % 2).astype(int)
            amp[start:start+len(idx)] *= (c+s*signs)[:,None]
            continue
        lo = (idx & (mask-1)) | ((idx & ~(mask-1)) << 1)
        hi = lo | mask
        low, high = amp[lo], amp[hi]
        if control is None:
            amp[lo],amp[hi] = c*low+s*high, c*high+s*low
        else:
            a, theta = control
            signs = 1-2*((lo >> a) & 1)
            phase = np.exp(2j*theta*signs)[:,None]
            amp[lo],amp[hi] = c*low+(s*phase)*high, c*high+(s*phase.conj())*low


def advance_active(amp, sites, gates, *, previous=None, spectral=True, notify=lambda t: None):
    """Continue a prepared core on its active qubits; previous is the last bridge applied."""
    indices = [{q: i+shift for i,q in enumerate(s)} for s,shift in zip(sites,(0,len(sites[0])))]
    for t, gate in enumerate(gates, 1):
        notify(t)
        if previous is not None:
            for index, ops in zip(indices, between(previous, gate)):
                mapped = []
                for kind, mask, angle in ops:
                    bits = sum(1 << i for q,i in index.items() if mask & (1 << q))
                    mapped.append((kind, bits, angle))
                if spectral:
                    for op in mapped:
                        apply_inplace(amp,*op)
                else:
                    amp = evolve(amp, mapped)
        a,b,theta,phi = gate
        bit = 1 << indices[1][b]
        pair = bit | (1 << indices[0][a])
        if spectral:
            apply_inplace(amp,"x",bit,phi,(indices[0][a],theta))
        else:
            amp = evolve(amp, [("z",pair,theta), ("x",bit,phi), ("z",pair,-theta)])
        previous = gate
    return amp


def active_state(n, prep, gates, notify, spectral=False, retain=False):
    # A spectator basis only needs as many columns as the prepared ring spans.
    half = n//2
    seen = [set(), set()]
    for t, gate in enumerate(gates, 1):
        for side in range(2):
            seen[side].add(gate[side])
        if not fits_core(n,seen,spectral):
            return dict(status="workspace estimate", first_unfinished=t)
    start = perf_counter()
    sites = [list(dict.fromkeys(g[i] for g in gates)) for i in (0, 1)]
    plus = np.full((1 << half, 1), 2**(-n/4), complex)
    bases, initial = [], []
    discarded = []
    for ops, active in zip(prep, sites):
        state = evolve(plus, ops).reshape((2,)*half)
        matrix = state.transpose(ring_order(half, active)).reshape(-1, 1 << len(active))
        if spectral:
            basis, s, vh = np.linalg.svd(matrix, full_matrices=False)
            rank = cut_rank_bound(half, active)
            loss = float(np.sum(s[rank:]**2) / np.sum(s**2))
            assert loss < 1e-18
            discarded.append(loss)
            basis = basis[:, :rank].copy()
            coords = (s[:rank]/np.linalg.norm(s[:rank]))[:, None]*vh[:rank]
        else:
            basis, coords = np.linalg.qr(matrix, mode="reduced")
        bases.append(basis)
        initial.append(coords.T)
    ar, er = initial[1].shape
    al, el = initial[0].shape
    amp = np.empty((ar,al,er,el),complex)
    np.multiply(initial[1][:,None,:,None],initial[0][None,:,None,:],out=amp)
    amp = amp.reshape(ar*al,er*el)
    amp = advance_active(amp, sites, gates, spectral=spectral, notify=notify)
    bit = len(sites[0]) + sites[1].index(gates[-1][1])
    x = x_readout(amp, bit, np.ones(amp.shape[1]))
    result = dict(status="ok", endpoint_x=x, fidelity_floor=math.prod(1-e for e in discarded),
                  spectator_dimensions=[q.shape[1] for q in bases], seconds=perf_counter()-start,
                  stored_amplitudes=int(amp.size + sum(q.size for q in bases)),
                  peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    if n == 16:
        al, ar = [1 << len(s) for s in sites]
        ql, qr = bases
        tensor = amp.reshape(ar, al, qr.shape[1], ql.shape[1])
        state = np.einsum("ye,xf,baef->ybxa", qr, ql, tensor, optimize=True).reshape((2,)*n)
        axis_order = ring_order(half, sites[1]) + [half+i for i in ring_order(half, sites[0])]
        restored = state.transpose(np.argsort(axis_order)).ravel()
        target = dense(n, prep, gates)
        result["reconstruction_error"] = float(np.linalg.norm(restored-target))
        assert result["reconstruction_error"] < 1e-10
    if retain:
        return result, (amp, bases, sites)
    return result


def problem(n, depth, pattern, seed):
    path = order_for(n//2,depth,pattern,seed)
    prep, gates = circuit(n,"mixed",seed,depth,path)
    if pattern == "neighbor" or pattern.startswith("loop"):
        first_a, first_b = gates[0][:2]
        gates = [((first_a+i) % (n//2),(first_b+i) % (n//2),theta,phi)
                 for i,(_,_,theta,phi) in zip(path,gates)]
    return path,prep,gates


def case(n, depth, pattern, seed, method):
    path,prep,gates = problem(n,depth,pattern,seed)
    def notify(t):
        print(t, file=sys.stderr, flush=True)
    if method in ("active","spectral"):
        return active_state(n,prep,gates,notify,spectral=method=="spectral")
    if method == "tiled":
        def fits(rows, rank):
            return 72*MIB + 6*rows*rank*16 + 64*rank*rank*max(1,rows//2048) < MEMORY
        loss = min(LOSS, math.sin(math.acos(math.sqrt(TARGET_FIDELITY))/depth)**2)
        return run_gates(n,prep,gates,n==16,fits,notify,loss)
    if len(set(path)) == 1:
        return compute_gates(n,"repeated",prep,gates)
    if len(set(path)) != depth:
        return dict(status="unsupported topology")
    if 64*MIB + 6*16*(1<<depth)**2 > MEMORY:
        return dict(status="workspace estimate", first_unfinished=next(i for i in range(1,depth+1)
                     if 64*MIB + 6*16*(1<<i)**2 > MEMORY))
    return compute_gates(n,"spreading",prep,gates)


def measure(n,d,p,s,m,trained=None):
    start = perf_counter()
    try:
        args = ([sys.executable,__file__,"case",str(n),str(d),p,str(s),m] if trained is None else
                [sys.executable,__file__,"dispatch",trained,str(n),str(d),p,str(s),m])
        proc = subprocess.run(args,
                              capture_output=True,text=True,timeout=DEADLINE)
        if proc.returncode:
            if proc.returncode != -9:
                raise RuntimeError(proc.stderr)
            row = dict(status="killed")
        else:
            row = json.loads(proc.stdout)
        progress = proc.stderr
    except subprocess.TimeoutExpired as exc:
        row = dict(status="deadline")
        progress = (exc.stderr or b"").decode()
    for line in progress.splitlines():
        if line.startswith("choice "):
            row["selected"] = line.split()[1]
        if row["status"] in ("deadline", "killed") and line.isdigit():
            row["in_progress_at_stop"] = int(line)
    row["worker_wall_s"] = perf_counter()-start
    return row


def features(n, d, order):
    unique = len(set(order))
    return np.array([n/2, np.log2(d), unique, np.log2(unique), d/unique,
                     sum(a != b for a,b in zip(order,order[1:]))/max(1,d-1)])


def eligible(n,d,order,contract,method):
    unique = len(set(order))
    if method == "active":
        return 70*MIB + 5*core_bytes(n,unique) + 64*(1 << (n//2)) <= MEMORY
    if method == "endpoint":
        return contract == "endpoint" and (unique == 1 or
                    (unique == d and 64*MIB + 6*16*(1<<d)**2 <= MEMORY))
    return True


def describe(job):
    n, depth, _, _ = job
    order, _, gates = problem(*job)
    sites = [{g[i] for g in gates} for i in (0,1)]
    ranks = [cut_rank_bound(n//2, side) for side in sites]
    x = np.r_[features(n,depth,order), np.log2(math.prod(ranks))]
    feasible = [m for m in METHODS if eligible(n,depth,order,"endpoint",m)]
    if fits_core(n,sites,True):
        feasible.append("spectral")
    return x, feasible


class TimeSelector:
    def __init__(self, train):
        samples = {m:[] for m in (*METHODS,"spectral")}
        for row in train:
            x, feasible = describe(row["job"])
            for m in feasible:
                run = row["methods"][m]
                time = run["seconds"] if run["status"]=="ok" else 2*DEADLINE
                samples[m].append((x,math.log(time)))
        self.training = {m:(np.stack([x for x,_ in rows]), np.array([y for _,y in rows]))
                         for m,rows in samples.items()}

    def select(self,job,contract):
        x, feasible = describe(job)
        scores = {}
        for m in feasible:
            if m == "endpoint" and contract == "state":
                continue
            xs,ys = self.training[m]
            distances = np.linalg.norm((xs-x)/[2,1,2,1,8,1,3],axis=1)
            idx = np.argsort(distances)[:3]
            scores[m] = np.average(ys[idx],weights=1/(.03+distances[idx])**2)
        return min(scores,key=scores.get)


def sweep(part, spectral_pass=False):
    assert int(Path("/sys/fs/cgroup/memory.max").read_text()) == MEMORY
    if part == "train":
        configs = [(24,8,"1"),(24,16,"3"),(24,6,"fresh"),(24,8,"fresh"),
                   (30,8,"1"),(30,16,"3"),(30,6,"fresh"),(30,8,"fresh"),
                   (34,16,"1"),(34,16,"4"),(34,6,"fresh"),(34,8,"fresh")]
        seeds = [4471]
    elif part == "test":
        configs = [(16,12,"3"),(16,8,"fresh"),(30,16,"4"),(30,7,"fresh"),(30,8,"fresh"),
                   (34,64,"1"),(34,32,"3"),(34,32,"4"),(34,7,"fresh"),(34,8,"fresh")]
        seeds = [4927,5171,6311]
    else:
        raise ValueError(part)
    if spectral_pass:
        extra = ([(24,7,"neighbor"),(34,7,"neighbor"),(34,9,"neighbor")] if part=="train" else
                 [(16,6,"neighbor"),(34,8,"neighbor"),(34,9,"neighbor"),(34,10,"neighbor")])
    else:
        extra = []
    for n,d,p in configs+extra:
        for s in seeds:
            rng = np.random.default_rng(n+d+s)
            candidates = ((*METHODS,"spectral") if (n,d,p) in extra else ("spectral",)) if spectral_pass else METHODS
            rows = {m:measure(n,d,p,s,m) for m in rng.permutation(candidates)}
            for row in rows.values():
                if row["status"]=="ok" and "fidelity_floor" in row:
                    assert row["fidelity_floor"]>=TARGET_FIDELITY-1e-10
            print(json.dumps(dict(job=[n,d,p,s],methods=rows)),flush=True)
        print(part,n,d,p,file=sys.stderr,flush=True)


if __name__ == "__main__":
    mode,*args = sys.argv[1:]
    if mode == "case":
        n,d,p,s,m = args
        print(json.dumps(case(int(n),int(d),p,int(s),m)))
    elif mode == "dispatch":
        trained,n,d,p,s,contract = args
        job = (int(n),int(d),p,int(s))
        model = TimeSelector(json.loads(Path(trained).read_text())["train"])
        method = model.select(job,contract)
        print("choice",method,file=sys.stderr,flush=True)
        print(json.dumps(case(*job,method)))
    elif mode == "resume":
        n = int(args[0])
        _,prep,gates = problem(n,32,"loop8",12309)
        _,(amp,bases,sites) = active_state(n,prep,gates[:16],lambda t:None,True,True)
        amp = advance_active(amp,sites,gates[16:],previous=gates[15])
        _,(reference,full_bases,_) = active_state(n,prep,gates,lambda t:None,True,True)
        basis_error = max(float(np.linalg.norm(q-r)) for q,r in zip(bases,full_bases))
        core_error = float(np.linalg.norm(amp-reference))
        assert basis_error < 1e-10 and core_error < 1e-10
        print(json.dumps(dict(qubits=n,split=16,total=32,basis_error=basis_error,
                              core_error=core_error)))
    elif mode in ("long","limit"):
        trained, = args
        assert int(Path("/sys/fs/cgroup/memory.max").read_text()) == MEMORY
        jobs = [(16,64,"loop8",7927,"state"),(34,11,"neighbor",7927,"state"),
                (34,8,"fresh",7927,"endpoint")]
        jobs += [(34,d,"loop8",s,"state") for d in (32,64,128,256) for s in (7927,8011)]
        if mode == "limit":
            jobs = [(34,d,"loop8",s,"state") for d in (512,1024) for s in (7927,8011)]
        for job in jobs:
            row = measure(*job,trained=trained)
            if job[2]=="loop8" and row["selected"] != "spectral" and row["status"]!="ok":
                row["spectral_check"] = measure(*job[:4],"spectral")
            print(json.dumps(dict(job=job,run=row)),flush=True)
    elif mode == "route":
        def combine(paths):
            records = {}
            for path in paths:
                for line in Path(path).read_text().splitlines():
                    row = json.loads(line)
                    records.setdefault(tuple(row["job"]),dict(job=row["job"],methods={}))["methods"].update(row["methods"])
            return list(records.values())
        train,test = [combine(args[i::2]) for i in (0,1)]
        model = TimeSelector(train)
        for row in test:
            row["selected"], row["routing_seconds"] = {}, {}
            for contract in ("state","endpoint"):
                start = perf_counter()
                row["selected"][contract] = model.select(row["job"],contract)
                row["routing_seconds"][contract] = perf_counter()-start
        print(json.dumps(dict(train=train,test=test,memory_mib=MEMORY//MIB,deadline=DEADLINE,
                              target_fidelity=TARGET_FIDELITY),indent=2))
    else:
        sweep(mode, "spectral" in args)
