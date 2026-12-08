"""Shift an eight-pair window over two rings, retaining the joint state as an MPS.

Run from the project in local/math-sha-gpu:1 with --cpus=1 --memory=768m
--memory-swap=768m and OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=1.
"""
import json
import math
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from budgeted_bridge_scaling import DEADLINE, MEMORY, MIB, circuit, dense

I = np.eye(2, dtype=complex)
X = I[::-1]
Z = np.diag([1., -1.])
# Physical index at site j is 2*right_j + left_j.
XL, XR = np.kron(I, X), np.kron(X, I)
ZL, ZR = np.kron(I, Z).diagonal(), np.kron(Z, I).diagonal()


def rotation(op, angle):
    return np.eye(4)*math.cos(angle)-1j*math.sin(angle)*op


def schedule(n, width, stride, mode, seed):
    half = n//2
    starts = list(range(0, half-width+1, stride))
    if starts[-1] != half-width:
        starts.append(half-width)
    if mode.startswith("fixed_"):
        starts = [0]*len(starts)
        mode = mode.removeprefix("fixed_")
    rng = np.random.default_rng(seed+291)
    order = []
    for j, start in enumerate(starts):
        ids = np.arange(start, start+width)
        if mode == "shuffle":
            rng.shuffle(ids)
        elif j % 2:
            ids = ids[::-1]
        order.extend(map(int, ids))
    prep, gates = circuit(n, "spreading", seed, len(order))
    return prep, [(i,i,t,p) for i,(_,_,t,p) in zip(order,gates)], starts


class Chain:
    def __init__(self, length, max_splits):
        self.a = [np.full((1,4,1),.5,complex) for _ in range(length)]
        self.center = 0
        self.loss_limit = math.sin(math.acos(math.sqrt(.99))/max_splits)**2
        self.error_angle = 0.
        self.splits = 0

    def right_qr(self, j):
        l,d,r = self.a[j].shape
        q,h = np.linalg.qr(self.a[j].reshape(l,d*r).T)
        self.a[j] = q.T.reshape(-1,d,r)
        self.a[j-1] = self.a[j-1] @ h.T

    def move(self, i):
        while self.center > i:
            self.right_qr(self.center)
            self.center -= 1
        while self.center < i:
            j = self.center
            l,d,r = self.a[j].shape
            q,h = np.linalg.qr(self.a[j].reshape(l*d,r))
            self.a[j] = q.reshape(l,d,-1)
            self.a[j+1] = np.tensordot(h,self.a[j+1],axes=1)
            self.center += 1

    def one(self, i, u):
        self.a[i] = np.einsum("ab,lbr->lar",u,self.a[i],optimize=True)

    def split(self, mat):
        u,s,v = np.linalg.svd(mat,full_matrices=False)
        power = s*s
        tail = np.cumsum(power[::-1])
        drop = min(len(s)-1, int(np.searchsorted(tail,self.loss_limit*tail[-1],side="right")))
        k = len(s)-drop
        loss = power[k:].sum()/tail[-1]
        self.error_angle += math.asin(math.sqrt(loss))
        self.splits += 1
        return u[:,:k].copy(), (s[:k]/np.linalg.norm(s[:k]))[:,None]*v[:k]

    def zz(self, p, q, signs, angle):
        lo,hi = sorted((p,q))
        self.move(lo)
        if hi == lo+1:
            l,_,r = self.a[lo].shape
            rr = self.a[hi].shape[-1]
            both = (self.a[lo].reshape(l*4,r) @ self.a[hi].reshape(r,4*rr)).reshape(l,4,4,rr)
            both *= np.exp(-1j*angle*np.outer(signs,signs))[None,:,:,None]
            u,sv = self.split(both.reshape(l*4,4*rr))
            self.a[lo],self.a[hi] = u.reshape(l,4,-1),sv.reshape(-1,4,rr)
        else:
            # cos(angle) I - i sin(angle) Z_p Z_q adds one two-valued bond.
            first,last = self.a[lo],self.a[hi]
            self.a[lo] = np.concatenate((math.cos(angle)*first,
                          (-1j*math.sin(angle))*first*signs[None,:,None]),axis=2)
            self.a[hi] = np.concatenate((last,last*signs[None,:,None]),axis=0)
            for j in range(lo+1,hi):
                old = self.a[j]
                l,d,r = old.shape
                block = np.zeros((2*l,d,2*r),complex)
                block[:l,:,:r] = old
                block[l:,:,r:] = old
                self.a[j] = block
            for j in range(hi,lo,-1):
                self.right_qr(j)
            for j in range(lo,hi):
                l,d,r = self.a[j].shape
                u,sv = self.split(self.a[j].reshape(l*d,r))
                self.a[j] = u.reshape(l,d,-1)
                self.a[j+1] = np.tensordot(sv,self.a[j+1],axes=1)
        self.center = hi

    def stats(self):
        return dict(state_bytes=sum(a.nbytes for a in self.a),
                    max_bond=max(a.shape[-1] for a in self.a),
                    peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                    fidelity_floor=math.cos(self.error_angle)**2)

    def observable(self, operators):
        env = np.ones((1,1),complex)
        for j,tensor in enumerate(self.a):
            acted = (np.einsum("ab,lbr->lar",operators[j],tensor,optimize=True)
                     if j in operators else tensor)
            env = np.einsum("ab,air,bis->rs",env,tensor.conj(),acted,optimize=True)
        return env.item().real

    def full(self):
        v = self.a[0][0]
        for tensor in self.a[1:]:
            v = np.tensordot(v,tensor,axes=1)
        half = len(self.a)
        axes = list(range(2*half-2,-1,-2)) + list(range(2*half-1,0,-2))
        return v.reshape((2,)*(2*half)).transpose(axes).ravel()


def run(n, width, stride, mode, seed, probe=False):
    start = perf_counter()
    prep,gates,starts = schedule(n,width,stride,mode,seed)
    half = n//2
    max_splits = 4*(half-1) + sum(abs(g[1]-h[1]) for g,h in zip(gates,gates[1:]))
    chain = Chain(half,max_splits)
    for layer,signs,op in zip(prep,(ZL,ZR),(XL,XR)):
        for kind,mask,angle in layer:
            sites = [i for i in range(half) if mask & (1<<i)]
            if kind == "z":
                chain.zz(*sites,signs,angle)
            else:
                chain.one(sites[0],rotation(op,angle))
    trace = []
    for t,(a,b,theta,phi) in enumerate(gates):
        if t:
            prev = gates[t-1][0]
            chain.one(prev,rotation(XL,.31)@rotation(XR,.27))
            if prev != b:
                chain.zz(prev,b,ZR,.43)
        phase = np.exp(-1j*theta*ZL*ZR)
        chain.one(a,phase.conj()[:,None]*rotation(XR,phi)*phase[None,:])
        if (t+1)%width == 0 or t == 0:
            step = dict(bridge=t+1,window=starts[t//width],seconds=perf_counter()-start,**chain.stats())
            trace.append(step)
            print(json.dumps(step),file=sys.stderr,flush=True)
    assert chain.splits == max_splits and chain.error_angle <= math.acos(math.sqrt(.99))+1e-10
    obs={0:np.diag(ZL),half-1:XR}
    correlation=chain.observable(obs)
    assert abs(chain.observable({})-1)<1e-9
    out = dict(status="ok",seconds=perf_counter()-start,trace=trace,**chain.stats(),
               retired_left_z_final_right_x=correlation,splits=chain.splits)
    if probe:
        initial_x = chain.observable({0:XL})
        final_x = chain.observable({half-1:XR})
        joint_x = chain.observable({0:XL,half-1:XR})
        out.update(first_left_x=initial_x,last_right_x=final_x,first_last_xx=joint_x,
                   connected_xx=joint_x-initial_x*final_x,
                   retired_tensor_bytes=sum(a.nbytes for a in chain.a[:starts[-1]]),
                   retired_boundary_bond=chain.a[starts[-1]-1].shape[-1] if starts[-1] else 1)
    if n <= 18:
        v = dense(n,prep,gates)
        approx=chain.full()
        f=float(abs(np.vdot(v,approx))**2)
        assert f+1e-10>=out["fidelity_floor"]
        idx=np.arange(len(v))
        exact=np.vdot(v,(1-2*(idx&1))*v[idx^(1<<(n-1))]).real
        assert abs(correlation-exact)<=2*math.sqrt(max(0,1-f))+1e-9
        out.update(dense_fidelity=f,dense_correlation_error=abs(correlation-exact))
        if probe:
            xx = np.vdot(v,v[idx^(1|(1<<(n-1)))]).real
            out["dense_xx_error"] = abs(xx-joint_x)
            assert out["dense_xx_error"] <= 2*math.sqrt(max(0,1-f))+1e-9
    return out


def measure(job, probe=False):
    start = perf_counter()
    try:
        p=subprocess.run([sys.executable,__file__,"probe-case" if probe else "case",*map(str,job)],capture_output=True,
                         text=True,timeout=DEADLINE)
        if p.returncode:
            if p.returncode != -9:
                raise RuntimeError(p.stderr)
            out=dict(status="killed",trace=[json.loads(s) for s in p.stderr.splitlines() if s])
        else:
            out=json.loads(p.stdout)
    except subprocess.TimeoutExpired as exc:
        lines=(exc.stderr or b"").decode().splitlines()
        out=dict(status="deadline",trace=[json.loads(s) for s in lines if s.endswith("}")])
    out["wall_s"]=perf_counter()-start
    return dict(job=job,run=out)


if __name__=="__main__":
    if sys.argv[1] in ("case","probe-case"):
        n,w,stride,mode,seed=sys.argv[2:]
        print(json.dumps(run(int(n),int(w),int(stride),mode,int(seed),sys.argv[1]=="probe-case")))
    else:
        assert int(Path("/sys/fs/cgroup/memory.max").read_text()) == MEMORY
        jobs = [(16,4,1,"scan"),(18,8,1,"shuffle"),(34,8,1,"scan"),
                (34,8,1,"shuffle"),(34,8,4,"scan"),(34,8,4,"shuffle")]
        if sys.argv[1]=="controls":
            jobs = [(34,8,1,"fixed_scan"),(34,8,1,"fixed_shuffle"),
                    (50,8,1,"scan"),(50,8,4,"scan"),(66,8,4,"scan")]
        if sys.argv[1]=="probe":
            jobs = [(16,4,1,"scan"),(34,8,1,"scan")]
        if sys.argv[1]=="wide":
            jobs = [(66,8,1,"scan")]
        for n,w,stride,mode in jobs:
            for seed in (9037,9581):
                row=measure((n,w,stride,mode,seed),sys.argv[1]=="probe")
                print(json.dumps(row),flush=True)
