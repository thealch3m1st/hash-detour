"""Carry a sum of product states across Ising bridges and through later local gates."""
import json
from math import cos,sin

import numpy as np


def evolve(amp,ops):
    # Columns are distinct terms when evolving one ring, or one dense state otherwise.
    addr=np.arange(len(amp),dtype=np.uint32)
    for kind,mask,angle in ops:
        if kind=='x':
            amp=cos(angle)*amp-1j*sin(angle)*amp[addr^mask]
        else:
            signs=1-2*(np.bitwise_count(addr&mask)%2).astype(int)
            amp=np.exp(-1j*angle*signs)[:,None]*amp
    return amp


def local_groups(ops):
    return ([(k,m,a) for k,m,a in ops if m<64],
            [(k,m>>6,a) for k,m,a in ops if 64<=m<4096])


def apply_pauli(v,mask,kind):
    addr=np.arange(len(v),dtype=np.uint32)
    if kind=='x':
        return v[addr^mask]
    signs=1-2*(np.bitwise_count(addr&mask)%2).astype(int)
    return v*signs[:,None]


def cross(left,right,qa,qb,theta,phi):
    # B† exp(-i phi X_b) B, B=exp(-i theta Z_a Z_b). Conjugating X_b
    # splits it into X_b cos(2 theta) + i Z_a Z_b X_b sin(2 theta).
    xr=apply_pauli(right,1<<qb,'x')
    first=cos(phi)*right-1j*sin(phi)*cos(2*theta)*xr
    second=sin(phi)*sin(2*theta)*apply_pauli(xr,1<<qb,'z')
    return (np.column_stack((left,apply_pauli(left,1<<qa,'z'))),
            np.column_stack((first,second)))


def recompress(left,right):
    # Factor only a small coefficient matrix, leaving the full joint state unmaterialized.
    ql,rl=np.linalg.qr(left,mode='reduced')
    qr,rr=np.linalg.qr(right,mode='reduced')
    u,s,vh=np.linalg.svd(rl@rr.T,full_matrices=False)
    keep=s>1e-12*s[0]
    return ql@(u[:,keep]*s[keep]),qr@vh[keep].T,s


def trial(seed,pairs,interleave=False):
    from compose_circuit_sections import make_circuit

    sections=make_circuit('noncommuting bridge',24,seed)
    first,last=local_groups(sections[0]),local_groups(sections[-1])
    plus=np.full((64,1),1/8,np.complex128)
    left,right=(evolve(plus,ops) for ops in first)
    dense=(right@left.T).reshape(-1,1)
    ranks=[]
    f1=[]
    for a,b in pairs:
        theta,phi=.64,.57
        joint=(1<<a)|(1<<(6+b))
        dense=evolve(dense,[('z',joint,theta),('x',1<<(6+b),phi),('z',joint,-theta)])
        left,right,s=recompress(*cross(left,right,a,b,theta,phi))
        ranks.append(left.shape[1])
        f1.append(float(s[0]**2/np.dot(s,s)))
        assert np.linalg.norm((right@left.T).reshape(-1,1)-dense)<1e-10
        if interleave and len(ranks)<len(pairs):
            left,right=evolve(left,last[0]),evolve(right,last[1])
            dense=evolve(dense,[(k,m,a) for k,m,a in sections[-1] if m<4096])
    left,right=evolve(left,last[0]),evolve(right,last[1])
    final_ops=[(k,m,a) for k,m,a in sections[-1] if m<4096]
    dense=evolve(dense,final_ops)
    err=float(np.linalg.norm((right@left.T).reshape(-1,1)-dense))
    assert err<1e-10
    return dict(seed=seed,endpoints=pairs,interleaved=interleave,ranks=ranks,best_single_product_fidelity=f1,
                final_error=err,stored_pair_amplitudes=left.size+right.size,dense_pair_amplitudes=dense.size)


if __name__=='__main__':
    settings={'one':([(5,0)],False),'repeated':([(5,0)]*3,False),
              'repeated_with_local_evolution':([(5,0)]*3,True),'distinct':([(5,0),(4,1),(3,2)],False)}
    print(json.dumps({k:[trial(seed,*setting) for seed in range(67329,67332)]
                      for k,setting in settings.items()},indent=2))
