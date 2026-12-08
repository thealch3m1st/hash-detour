"""Compose tensor factors and verified bit-flip symmetries across changing Ising circuits."""
import argparse
import json
from dataclasses import dataclass
from math import cos, sin
from statistics import median
from time import perf_counter

import numpy as np
import torch
import triton
import triton.language as tl
from dense_random_stress import gates as random_gates, cpu_reference


@dataclass(frozen=True)
class Factor:
    sites: tuple
    symmetric: bool

    @property
    def bits(self):
        return len(self.sites)-int(self.symmetric)

    def features(self, physical_flip):
        word=sum(((physical_flip>>q)&1)<<j for j,q in enumerate(self.sites))
        mask=(1<<self.bits)-1
        return (word & mask) ^ (mask if word>>self.bits else 0)

    def phase(self, physical_mask):
        if self.symmetric:
            assert physical_mask.bit_count()%2==0
        return sum(((physical_mask>>q)&1)<<j for j,q in enumerate(self.sites[:self.bits]))


@triton.jit
def _mix(a,n:tl.constexpr,flip:tl.constexpr,c,s,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    if flip:
        pivot=flip & -flip
        lo=(i&(pivot-1)) | ((i&~(pivot-1))<<1)
        hi=lo^flip
        ok=i<n//2
        x=tl.load(a+2*lo,ok,0)
        y=tl.load(a+2*lo+1,ok,0)
        u=tl.load(a+2*hi,ok,0)
        v=tl.load(a+2*hi+1,ok,0)
        tl.store(a+2*lo,c*x+s*v,ok)
        tl.store(a+2*lo+1,c*y-s*u,ok)
        tl.store(a+2*hi,c*u+s*y,ok)
        tl.store(a+2*hi+1,c*v-s*x,ok)
    else:
        x=tl.load(a+2*i,i<n,0)
        y=tl.load(a+2*i+1,i<n,0)
        tl.store(a+2*i,c*x+s*y,i<n)
        tl.store(a+2*i+1,c*y-s*x,i<n)


@triton.jit
def _unitary(a,n,bit,ar,ai,br,bi,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    lo=(i&(bit-1))|((i&~(bit-1))<<1)
    hi=lo|bit
    ok=i<n//2
    x=tl.load(a+2*lo,ok,0)
    y=tl.load(a+2*lo+1,ok,0)
    u=tl.load(a+2*hi,ok,0)
    v=tl.load(a+2*hi+1,ok,0)
    tl.store(a+2*lo,ar*x-ai*y+br*u-bi*v,ok)
    tl.store(a+2*lo+1,ar*y+ai*x+br*v+bi*u,ok)
    tl.store(a+2*hi,-br*x-bi*y+ar*u+ai*v,ok)
    tl.store(a+2*hi+1,-br*y+bi*x+ar*v-ai*u,ok)


@triton.jit
def _cz(a,n,mask,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    sign=tl.where((i&mask)==mask,-1.,1.)
    for k in tl.static_range(2):
        tl.store(a+2*i+k,sign*tl.load(a+2*i+k,i<n,0),i<n)


@triton.jit
def _phase(a,n:tl.constexpr,mask,c,s,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    x=tl.load(a+2*i,i<n,0)
    y=tl.load(a+2*i+1,i<n,0)
    pc=tl.inline_asm_elementwise("popc.b32 $0,$1;","=r,r",[(i&mask).to(tl.uint32)],
                                 dtype=tl.uint32,is_pure=True,pack=1)
    t=tl.where((pc&1)==0,s,-s)
    tl.store(a+2*i,c*x+t*y,i<n)
    tl.store(a+2*i+1,c*y-t*x,i<n)


@triton.jit
def _product(out,source,lut,n:tl.constexpr,scale,FIRST:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    j=(tl.load(lut+(i&255)) ^ tl.load(lut+256+((i>>8)&255)) ^ tl.load(lut+512+((i>>16)&255)))
    x=scale*tl.load(source+2*j,i<n,0)
    y=scale*tl.load(source+2*j+1,i<n,0)
    if not FIRST:
        re=tl.load(out+2*i,i<n,0)
        im=tl.load(out+2*i+1,i<n,0)
        x,y=re*x-im*y,re*y+im*x
    tl.store(out+2*i,x,i<n)
    tl.store(out+2*i+1,y,i<n)


def transfer(old,new):
    assert set(old.sites)<=set(new.sites)
    # Lift a new representative (its omitted spin, if any, is zero) into each old factor.
    columns=[old.features(1<<q) for q in new.sites[:new.bits]]
    table=np.zeros((3,256),np.int32)
    for j,col in enumerate(columns):
        table[j//8] ^= (((np.arange(256)>>(j%8))&1)*col).astype(np.int32)
    return torch.tensor(table,device='cuda')


def make_circuit(name,n,seed):
    if name=='unrestricted random':
        ops=[]
        for k,(q,p,*weights) in enumerate(random_gates(n,12,seed)):
            if k%n==0: ops.append([])
            ops[-1].append(('u',1<<q,weights))
            if p>=0: ops[-1].append(('cz',(1<<p)|(1<<q),None))
        return ops
    rng=np.random.default_rng(seed)
    size=n//4
    rings=[[(k*size+j,k*size+(j+1)%size) for j in range(size)] for k in range(4)]
    edges=sum(rings,[])
    bridges=[(size-1,size),(3*size-1,3*size),(2*size-1,2*size)]
    sections=[]
    for stage in range(3):
        if name=='joining MaxCut':
            graph=edges+bridges[:(0,2,3)[stage]]
        elif name=='random matching Ising':
            order=rng.permutation(n)
            graph=list(zip(map(int,order[::2]),map(int,order[1::2])))
        else:
            graph=edges
        ops=[]
        for _ in range(2):
            for a,b in graph:
                ops.append(('z',(1<<a)|(1<<b),rng.uniform(.15,1.0)))
            if name=='random matching Ising':
                ops.extend(('z',1<<q,rng.uniform(-1.,1.)) for q in range(n))
            ops.extend(('x',1<<q,rng.uniform(.15,1.0)) for q in range(n))
        if name=='temporary field' and stage==1:
            ops.append(('z',1,.65))
        sections.append(ops)
    if name in ('verified echo','perturbed echo'):
        # Give the middle section both a bridge and a parity-breaking field.
        middle=sections[1]+[('z',(1<<(size-1))|(1<<size),.72),('z',1,.65)]
        inverse=[(k,m,-a) for k,m,a in reversed(middle)]
        if name=='perturbed echo':
            k,m,a=inverse[1]
            inverse[1]=(k,m,a+.24)
        return [sections[0],middle,inverse,sections[2]]
    if name in ('commuting bridge','noncommuting bridge'):
        bridge=(1<<(size-1))|(1<<size)
        kind='z' if name=='commuting bridge' else 'x'
        return [sections[0],[('z',bridge,.64),(kind,1<<size,.57),('z',bridge,-.64)],sections[2]]
    return sections


def inverse_pair(a,b):
    return len(a)==len(b) and all(k in ('x','z') and (k,m,-angle)==other
                                  for (k,m,angle),other in zip(reversed(a),b))


def simplify(ops):
    # Adjacent sections may be inspected. Rewrite only inside an unobserved section.
    if len(ops)==3 and inverse_pair(ops[:1],ops[2:]):
        k1,m1,_=ops[0]
        k2,m2,_=ops[1]
        if k2 in ('x','z') and (k1==k2 or (m1&m2).bit_count()%2==0):
            return ops[1:2]
    return ops


def layouts(sections,n,mode):
    parts=[{q} for q in range(n)]
    fields=set()
    plans=[]
    for ops in sections:
        for kind,mask,_ in ops:
            if kind=='x': continue
            sites={q for q in range(n) if mask&(1<<q)}
            if len(sites)==1 or kind=='cz':
                fields.update(sites)
            touched=[v for v in parts if sites&v]
            parts=[v for v in parts if not sites&v]+[set.union(*touched)]
        groups=[set(range(n))] if mode=='dense' else parts
        factors=[Factor(tuple(sorted(v)),mode=='composed' and not (v&fields)) for v in groups]
        plans.append(sorted(factors,key=lambda f:f.sites))
    return plans


def handoff(before,after):
    moves=[]
    for f in after:
        if f in before:
            moves.append((f,None,1.))
        else:
            ingredients=[(g,transfer(g,f)) for g in before if set(g.sites)<=set(f.sites)]
            assert sum(len(g.sites) for g,_ in ingredients)==len(f.sites)
            scale=2.**((int(f.symmetric)-sum(g.symmetric for g,_ in ingredients))/2.)
            moves.append((f,ingredients,scale))
    return moves


def combine(states,moves):
    result={}
    for f,ingredients,scale in moves:
        if ingredients is None:
            result[f]=states[f]
            continue
        length=1<<f.bits
        out=torch.empty((length,2),device='cuda',dtype=torch.float32)
        for j,(g,lut) in enumerate(ingredients):
            _product[(triton.cdiv(length,256),)](out,states[g],lut,length,scale if j==0 else 1.,j==0,256)
        result[f]=out
    return result


def prepare(sections,n,mode):
    if mode=='composed':
        sections=[simplify(ops) for ops in sections]
    plans=layouts(sections,n,mode)
    stages=[]
    restores=set()
    if mode=='composed':
        for t in range(2,len(sections)):
            if inverse_pair(sections[t-1],sections[t]):
                restores.add(t)
                # With exact reversal the input state certificate holds again.
                if t+1<len(plans):
                    plans[t+1:]=layouts(sections[:t-1]+sections[t+1:],n,mode)[t-1:]
    for t,(ops,factors) in enumerate(zip(sections,plans)):
        owner={q:f for f in factors for q in f.sites}
        gates=[]
        for kind,mask,angle in ops:
            f=owner[(mask&-mask).bit_length()-1]
            word=f.features(mask) if kind in ('x','u') else f.phase(mask)
            params=angle if kind=='u' else () if kind=='cz' else (cos(angle),sin(angle))
            gates.append((kind,f,word,params))
        before=plans[t-3] if t-1 in restores else plans[t-1]
        stages.append((handoff(before,factors) if t else [],gates,t+2 in restores,t in restores))
    return plans,stages


def execute(plans,stages,inspect=None):
    states={}
    for f in plans[0]:
        x=torch.zeros((1<<f.bits,2),device='cuda',dtype=torch.float32)
        x[:,0].fill_(len(x)**-.5)
        states[f]=x
    saved=None
    for t,(moves,gates,save,restore) in enumerate(stages):
        if moves:
            states=combine(states,moves)
        for kind,f,word,params in gates:
            a=states[f]
            if kind=='z':
                _phase[(triton.cdiv(len(a),256),)](a,len(a),word,*params,256)
            elif kind=='cz':
                _cz[(triton.cdiv(len(a),256),)](a,len(a),word,256)
            elif kind=='u':
                _unitary[(triton.cdiv(len(a)//2,256),)](a,len(a),word,*params,256)
            else:
                count=len(a)//2 if word else len(a)
                _mix[(triton.cdiv(count,256),)](a,len(a),word,*params,256)
        if inspect:
            inspect(t,states)
        if save:
            saved={f:a.clone() for f,a in states.items()}
        if restore:
            states=saved
            saved=None
    return states


def expand(states,n):
    full=Factor(tuple(range(n)),False)
    if full in states: return states[full]
    return combine(states,handoff(states,[full]))[full]


def cpu_pauli(sections,n):
    labels=np.arange(1<<n,dtype=np.uint32)
    amp=np.full(len(labels),len(labels)**-.5,dtype=np.complex128)
    for ops in sections:
        for kind,mask,a in ops:
            if kind=='x':
                amp=cos(a)*amp-1j*sin(a)*amp[labels^mask]
            else:
                signs=1-2*(np.bitwise_count(labels&mask)%2).astype(int)
                amp*=np.exp(-1j*a*signs)
        yield amp.copy()


def score(name,n,seed):
    sections=make_circuit(name,n,seed)
    rows={}
    checkpoints=[]
    norm_errors=[]
    cpu_errors=[]
    echo_overlap=None
    best_product_fidelity=None
    cpu_checks=(list(cpu_pauli(sections,n)) if n<=12 and name!='unrestricted random' else None)
    for mode in ('dense','product','composed'):
        plans,stages=prepare(sections,n,mode)
        errors=[]
        field_projection=[]
        def check(t,states):
            nonlocal echo_overlap,best_product_fidelity
            full=expand(states,n)
            if mode=='dense':
                checkpoints.append(full.cpu().clone())
                if cpu_checks is not None:
                    cpu_errors.append(float(np.linalg.norm(torch.view_as_complex(full).cpu().numpy()-cpu_checks[t])))
                if name=='unrestricted random' and n<=12 and t==len(sections)-1:
                    expected=cpu_reference(n,random_gates(n,12,seed))
                    cpu_errors.append(float(np.linalg.norm(torch.view_as_complex(full).cpu().numpy()-expected)))
                mass=torch.linalg.vector_norm(full).item()**2
                norm_errors.append(abs(1-mass))
                if name=='temporary field':
                    # Flip all spins of the first ring. Projector onto its even sector is (I+F)/2.
                    blocks=torch.view_as_complex(full).reshape(-1,1<<(n//4))
                    overlap=torch.sum((blocks.conj()*blocks.flip([1])).real,dtype=torch.float64).item()
                    field_projection.append((1+overlap/mass)/2)
                if t==2 and 'echo' in name:
                    x=torch.view_as_complex(checkpoints[0]).to(full.device)
                    y=torch.view_as_complex(full)
                    overlap=torch.vdot(x,y).abs().item()
                    echo_overlap=overlap**2/(torch.linalg.vector_norm(x).item()**2*mass)
            else:
                diff=torch.linalg.vector_norm(full-checkpoints[t].to(full.device)).item()
                errors.append(diff)
                assert diff<2e-5,(name,mode,t,diff)
                if mode=='product' and t==1 and 'commuting bridge' in name:
                    # The two joined rings are isolated from the rest here. Their largest
                    # squared Schmidt coefficient is the best possible product fidelity.
                    pair=next(a for f,a in states.items() if len(f.sites)==n//2)
                    matrix=torch.view_as_complex(pair).reshape(1<<(n//4),-1).cpu().numpy()
                    singular=np.linalg.svd(matrix.astype(np.complex128),compute_uv=False)
                    best_product_fidelity=float(singular[0]**2/np.sum(singular**2))
        execute(plans,stages,check)
        durations=[]
        torch.cuda.synchronize()
        allocated=torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(3):
            torch.cuda.synchronize()
            start=perf_counter()
            execute(plans,stages)
            torch.cuda.synchronize()
            durations.append(perf_counter()-start)
        rows[mode]=dict(times=durations,median=median(durations),relative_l2_checkpoints=errors,
                        peak_execution_bytes=int(torch.cuda.max_memory_allocated()-allocated),
                        coordinate_bits=[[f.bits for f in p] for p in plans],
                        persistent_amplitudes=[sum(1<<f.bits for f in p) for p in plans])
        if field_projection: rows[mode]['even_sector_mass']=field_projection
    assert max(norm_errors)<1e-5 and max(cpu_errors,default=0.)<1e-5
    return dict(name=name,seed=seed,n=n,gate_counts=list(map(len,sections)),methods=rows,
                echo_return_fidelity=echo_overlap,bridge_best_product_fidelity=best_product_fidelity,
                cpu_check_errors=cpu_errors,norm_errors=norm_errors)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--qubits',type=int,default=24,choices=(12,16,20,24))
    parser.add_argument('--seeds',type=int,default=3)
    args=parser.parse_args()
    records=[score(f,args.qubits,67329+seed) for seed in range(args.seeds)
             for f in ('independent rings','joining MaxCut','temporary field','random matching Ising',
                       'unrestricted random','verified echo','perturbed echo','commuting bridge','noncommuting bridge')]
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(),records=records),indent=2))
