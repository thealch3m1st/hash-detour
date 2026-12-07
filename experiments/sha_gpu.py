"""CUDA/Triton backend for the constrained SHA state updates."""
import numpy as np
import torch
import triton
import triton.language as tl

from sha256_disturbance import K
from carrier_tables import code, inverse, pads
from carrier_tables import WORDS, step


@triton.jit
def _ror(x, n: tl.constexpr):
    return (x >> n) | (x << (32-n))


@triton.jit
def _fresh(words,kw):
    a,b,c,d,e,f,g,h=words
    s1=_ror(e,6)^_ror(e,11)^_ror(e,25)
    t=h+s1+(g^(e&(f^g)))+kw
    s0=_ror(a,2)^_ror(a,13)^_ror(a,22)
    return t+s0+((a&b)^(c&(a^b))),d+t


@triton.jit
def _pop(x):
    return tl.inline_asm_elementwise('popc.b32 $0, $1;',constraints='=r,r',args=[x],
                                     dtype=tl.int32,is_pure=True,pack=1)


@triton.jit
def _carrier_kernel(S,F,C,P,COUNTS,KW,OUT,N,G,R,SEED,LOOK:tl.constexpr,B:tl.constexpr,BOUNDED:tl.constexpr=False, MIXER:tl.constexpr=False,
                    STRIDED:tl.constexpr=False, FLIP=0, GAMMA=0,WIDE:tl.constexpr=False,PACKED_RNG:tl.constexpr=False, IDS=None, LOGICAL_N:tl.constexpr=0,DEST=None):
    group=tl.program_id(1)
    col=tl.program_id(0)*B+tl.arange(0,B)
    valid=col<2*N
    parent=col%N
    if LOGICAL_N:
        tl.static_assert(MIXER and PACKED_RNG)
        logical_parent=tl.load(IDS+parent,valid,other=0)
        logical_col=logical_parent+tl.where(col<N,0,LOGICAL_N)
        full_n=LOGICAL_N
    else:
        logical_parent=parent
        logical_col=col
        full_n=N
    words=()
    for j in tl.static_range(8):
        words+=(tl.load(S+(group*8+j)*N*(2 if STRIDED else 1)+parent,valid,other=0).to(tl.uint32),)
    if BOUNDED:
        salt=tl.load(KW+R)
        sx=(words[0]^words[5]^salt)&31
        sy=(words[1]^words[6]^salt)&31
        x=(words[7]>>sx)|(words[7]<<((0-sx)&31))
        y=(words[3]>>sy)|(words[3]<<((0-sy)&31))
        delta=(x^y)&(1<<((words[2]^words[4]^salt)&31))
        wx,wy=_pop(x^delta),_pop(y^delta)
        take=(wx>=14)&(wx<=18)&(wy>=14)&(wy<=18)
        a,e=tl.where(take,x^delta,x),tl.where(take,y^delta,y)
    else:
        a,e=_fresh(words,tl.load(KW+R))
    rolled=(a,words[0],words[1],words[2],e,words[4],words[5],words[6])
    low=()
    pad_bin=()
    eligible=valid
    if MIXER:
        flip_label = logical_parent^FLIP if DEST is None else tl.load(DEST+parent,valid,other=0)
        branch_label = tl.where(col<N,logical_parent,flip_label)
    for j in tl.static_range(8):
        if MIXER:
            if j==2 and WIDE:
                digit=branch_label>>16
            elif j==3:
                digit=branch_label&65535
            elif j==7:
                cost=tl.load(F+parent,valid,other=0)
                digit=(tl.where(col<N,0,24)-GAMMA*cost)&31
            else:
                digit=tl.full((B,),0,tl.int32)
        else:
            limb=tl.load(F+col*G*2+group*2+j//4,valid,other=0).to(tl.uint64)
            digit=((limb>>(48-16*(j%4)))&65535).to(tl.int32)
        low+=(tl.load(C+digit),)
        index=_pop(rolled[j])-14
        eligible=eligible&(index>=0)&(index<=4)
        pad_bin+=(tl.minimum(4,tl.maximum(0,index)),)
    if PACKED_RNG:
        tl.static_assert(BOUNDED)
        # Four Philox outputs per counter. Counters for retries are disjoint.
        counter=2*(group.to(tl.uint64)*(2*full_n)+logical_col.to(tl.uint64))
        draws=tl.randint4x(SEED,counter)+tl.randint4x(SEED,counter+1)
        ok=eligible
        counts=()
        thresholds=()
        for j in tl.static_range(8):
            idx=pad_bin[j]
            count=tl.where((idx==0)|(idx==4),495,tl.where(idx==2,924,792)).to(tl.uint32)
            threshold=tl.where((idx==0)|(idx==4),4294967296%495,
                               tl.where(idx==2,4294967296%924,4294967296%792)).to(tl.uint32)
            counts+=(count,)
            thresholds+=(threshold,)
            u=draws[j].to(tl.uint32)
            ok=ok&((u*count)>=threshold)
            k=tl.umulhi(u,count)
            pad=tl.load(P+idx*924+k.to(tl.int32))
            tl.store(OUT+(group*8+j)*(2*N)+col,low[j]|(pad<<20),valid)
        pending=eligible&(~ok)
        attempt=1
        while (tl.sum(pending.to(tl.int32),0)>0)&(attempt<512):
            offset=counter+attempt.to(tl.uint64)*G*(4*full_n)
            draws=tl.randint4x(SEED,offset)+tl.randint4x(SEED,offset+1)
            ok=pending
            for j in tl.static_range(8):
                u=draws[j].to(tl.uint32)
                ok=ok&((u*counts[j])>=thresholds[j])
                k=tl.umulhi(u,counts[j])
                pad=tl.load(P+pad_bin[j]*924+k.to(tl.int32))
                tl.store(OUT+(group*8+j)*(2*N)+col,low[j]|(pad<<20),pending)
            pending=pending&(~ok)
            attempt+=1
        tl.store(OUT+group*8*(2*N)+col,0,valid&((~eligible)|pending))
        return
    # An unwritten lane remains zero. The wrapper reports it as an error.
    pending=eligible
    attempt=0
    while (tl.sum(pending.to(tl.int32),0)>0) & (attempt<512):
        edited=()
        ok=pending
        for j in tl.static_range(8):
            idx=pad_bin[j]
            count=tl.load(COUNTS+idx)
            # Keep the retry counter distinct even for millions of output lanes.
            offset=((attempt.to(tl.uint64)*G+group)*(2*N)+col)*8+j
            draw=tl.randint(SEED,offset).to(tl.uint32)
            if BOUNDED:
                # Discard the incomplete residue cycle of a 32-bit random draw.
                threshold=((0-count).to(tl.uint32))%count
                ok=ok&(draw>=threshold)
            pad=tl.load(P+idx*924+(draw%count).to(tl.int32))
            edited+=(low[j]|(pad<<20),)
        if LOOK and not BOUNDED:
            na,ne=_fresh(edited,tl.load(KW+((R+1)%64)))
            ca,ce=_pop(na),_pop(ne)
            ok=ok&(ca>=14)&(ca<=18)&(ce>=14)&(ce<=18)
        for j in tl.static_range(8):
            tl.store(OUT+(group*8+j)*(2*N)+col,edited[j],ok)
        pending=pending&(~ok)
        attempt+=1
    if MIXER:
        # Buffers are reused. Mark any failed lane so the merge detects it.
        tl.store(OUT+group*8*(2*N)+col,0,valid&((~eligible)|pending))


class GpuCarrier:
    """Batch all 128-bit carrier groups. Return the physically decoded labels."""
    def __init__(self, audit=False, bounded=False, packed_rng=False):
        self.packed_rng=packed_rng
        self.bounded=bounded
        self.audit=audit
        padded=np.zeros((5,924),np.uint32)
        for i,values in enumerate(pads[4:9]):
            padded[i,:len(values)]=values
        self.code=self._gpu(code)
        self.padding=self._gpu(padded)
        self.counts=self._gpu(np.array([len(v) for v in pads[4:9]],np.uint32))
        self.kw=self._gpu(np.array([(k+w)&0xffffffff for k,w in zip(K,WORDS)],np.uint32))

    @staticmethod
    def _gpu(arr):
        return torch.from_numpy(np.ascontiguousarray(arr)).to('cuda')

    def __call__(self,carriers,fields,l,steps,rng):
        host=np.stack(carriers)
        groups,_,n=host.shape
        r=l%64
        s=self._gpu(host)
        f=self._gpu(fields.astype(np.uint64,copy=False))
        output=torch.zeros((groups,8,2*n),device='cuda',dtype=torch.uint32)
        _carrier_kernel[(triton.cdiv(2*n,32),groups)](
            s,f,self.code,self.padding,self.counts,self.kw,output,n,groups,r,
            int(rng.integers(1,2**31)),l+1<steps,32,self.bounded,False,False,0,0,False,self.packed_rng)
        result=output.cpu().numpy()
        if np.any(result==0):
            raise RuntimeError('GPU carrier left a lane invalid or exhausted its padding search')
        digits=inverse[result&0xfffff]
        if (digits<0).any():
            raise RuntimeError('GPU state has an invalid payload')
        if self.audit:
            if self.bounded:
                from bounded_edit_round import round_state
                w=np.tile(np.bitwise_count(round_state(host,r)),(1,1,2))
            else:
                before=step(np.tile(host.transpose(1,0,2),(1,1,2)),r,np.uint32(WORDS[r]))
                w=np.bitwise_count(before.transpose(1,0,2))
            assert ((w>=14)&(w<=18)).all()
            assert np.array_equal(np.bitwise_count(result),w)
            if not self.bounded and l+1<steps:
                next_r=(r+1)%64
                nxt=step(result.transpose(1,0,2),next_r,np.uint32(WORDS[next_r]))
                weights=np.bitwise_count(nxt)
                assert ((weights>=14)&(weights<=18)).all()
        limbs=np.zeros((groups,2,2*n),np.uint64)
        digits=digits.reshape(groups,2,4,2*n)
        for j in range(4):
            limbs=(limbs<<16)|digits[:,:,j].astype(np.uint64)
        return list(result),limbs.reshape(groups*2,2*n).T
