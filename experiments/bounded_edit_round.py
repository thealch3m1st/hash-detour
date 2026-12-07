"""A reversible round on band-limited states and a uniform conditional edit sampler.

Each target digit selects the existing 20-bit weight-ten code. For a word of
weight w, all C(12, w-10) padding choices are equally likely. The XOR edit is
the rolled word XOR the sampled word. This is an experimental carrier function.
"""
import numpy as np
from sha256_disturbance import K
from carrier_tables import code,inverse,pads
from carrier_tables import WORDS

TW=np.array([(k+w)&0xffffffff for k,w in zip(K,WORDS)],np.uint32)
sizes=np.array([len(p) for p in pads[4:9]],np.uint32)
padding=np.zeros((5,max(sizes)),np.uint32)
for i,p in enumerate(pads[4:9]):
    padding[i,:len(p)]=p

def rotate_right(word,amount):
    return (word>>amount)|(word<<((-amount)&31))

def round_state(s,r):
    """Input layout (groups, 8, parents); only in-band states are supported."""
    a,b,c,d,e,f,g,h=s.transpose(1,0,2)
    x=rotate_right(h,(a^f^TW[r])&31)
    y=rotate_right(d,(b^g^TW[r])&31)
    bit=np.uint32(1)<<((c^e^TW[r])&31)
    delta=(x^y)&bit
    nx,ny=x^delta,y^delta
    wx,wy=np.bitwise_count(nx),np.bitwise_count(ny)
    take=(wx>=14)&(wx<=18)&(wy>=14)&(wy<=18)
    return np.stack((np.where(take,nx,x),a,b,c,np.where(take,ny,y),e,f,g),axis=1)

def decode_batch(result):
    g,_,n=result.shape
    digits=inverse[result&0xfffff]
    if (digits<0).any():
        raise ValueError('invalid label code')
    digits=digits.reshape(g,2,4,n)
    limbs=np.zeros((g,2,n),np.uint64)
    for j in range(4):
        limbs=(limbs<<16)|digits[:,:,j].astype(np.uint64)
    return limbs.reshape(g*2,n).T

def cpu_carrier(carriers,fields,l,steps,rng):
    rolled=round_state(np.stack(carriers),l%64)
    counts=np.bitwise_count(rolled).astype(np.int32)-14
    if np.any((counts<0)|(counts>4)):
        raise ValueError('input outside the supported band')
    bins=np.tile(counts,(1,1,2))
    picks=rng.integers(sizes[bins],dtype=np.uint32)
    words=fields.astype(np.uint64,copy=False).T.reshape(len(carriers),2,1,-1)
    shifts=np.array([48,32,16,0],np.uint64)[None,None,:,None]
    digits=((words>>shifts)&65535).reshape(bins.shape)
    result=code[digits]|(padding[bins,picks]<<20)
    return list(result),decode_batch(result)
