"""Search indexed random byte streams on CUDA and independently replay every finalist."""
import argparse
import json

import numpy as np
import torch
import triton
import triton.language as tl

from bench_trace_messages import crc_byte
from crc_six_ahead import replay
from streaming_side_bits import H, PAD, code, options, run


@triton.jit
def _mix(counter):
    z=counter + 0x9e3779b97f4a7c15
    z=(z^(z>>30))*0xbf58476d1ce4e5b9
    z=(z^(z>>27))*0x94d049bb133111eb
    return z^(z>>31)


@triton.jit
def _screen(edges, crc_table, result, start, count:tl.constexpr, target:tl.constexpr, B:tl.constexpr):
    local=tl.program_id(0)*B+tl.arange(0,B)
    base=(start.to(tl.uint64)+local.to(tl.uint64))*256
    crc=(_mix(base)&65535).to(tl.int32)
    frontier=(local<count).to(tl.int32)
    t=1
    while (t<=target) & (tl.max(frontier,0)!=0):
        byte=(_mix(base+t.to(tl.uint64))&255).to(tl.int32)
        graph=tl.load(edges+crc*256+byte,frontier!=0,0).to(tl.int32)
        # Bits 3*i through 3*i+2 are the outgoing edges from representation i.
        frontier=(tl.where((frontier&1)!=0,graph,0) |
                  tl.where((frontier&2)!=0,graph>>3,0) |
                  tl.where((frontier&4)!=0,graph>>6,0))&7
        crc=((crc<<8)&65535)^tl.load(crc_table+((crc>>8)^byte)).to(tl.int32)
        t+=1
    tl.store(result+local,frontier!=0,local<count)


def random_word(counter):
    mask=(1<<64)-1
    z=(counter+0x9e3779b97f4a7c15)&mask
    z=((z^(z>>30))*0xbf58476d1ce4e5b9)&mask
    z=((z^(z>>27))*0x94d049bb133111eb)&mask
    return z^(z>>31)


def make_inputs(ids):
    x=np.array([random_word(i*256)&65535 for i in ids])
    source=np.array([[random_word(i*256+t)&255 for i in ids] for t in range(1,H+1)],np.int64)
    states=[x]
    for byte in source:
        states.append(crc_byte(states[-1],byte))
    pad=np.array([random_word(i*256+H+1)%len(PAD) for i in ids])
    return np.array(states),source,code[x] | (PAD[pad]<<20)


def edge_table():
    old=np.arange(65536)
    words,valid=options(old)
    table=np.empty((65536,256),np.int16)
    for byte in range(256):
        nxt=crc_byte(old,byte)
        bits=np.zeros(len(old),np.int16)
        for i in range(3):
            for j in range(3):
                ok=valid[:,i] & valid[nxt,j] & (np.bitwise_count(words[:,i]^words[nxt,j])<=8)
                bits |= ok.astype(np.int16)<<(3*i+j)
        table[:,byte]=bits
    return torch.as_tensor(table,device='cuda')


def search(start,count,target):
    graph=edge_table()
    table=torch.as_tensor(crc_byte(0,np.arange(256)).astype(np.int32),device='cuda')
    def qualify(start,size,target):
        result=torch.empty(size,device='cuda',dtype=torch.bool)
        _screen[(triton.cdiv(size,64),)](graph,table,result,start,size,target,64,num_warps=2)
        return (torch.nonzero(result).flatten().cpu().numpy()+start).tolist()
    # Compare every positive and negative on an independent scalar-distance implementation.
    sample=4096
    steps,_,_=make_inputs(range(start,start+sample))
    old,_=options(steps[0])
    live=np.zeros((sample,3),bool)
    live[:,0]=True
    for t in range(1,17):
        new,ok=options(steps[t])
        live=(live[:,:,None] & (np.bitwise_count(old[:,:,None]^new[:,None,:])<=8)).any(axis=1)&ok
        old=new
        if t in (1,8,16):
            assert qualify(start,sample,t)==(start+np.flatnonzero(live.any(axis=1))).tolist()
    winners=[]
    for begin in range(start,start+count,1<<23):
        winners.extend(qualify(begin,min(1<<23,start+count-begin),target))
    records=[]
    if winners:
        states,source,init=make_inputs(winners)
        paths={}
        def inspect(h,frames,states,source,opts,lengths,offsets):
            paths[h]=frames,lengths,offsets
            if h==12:
                for j,index in enumerate(winners):
                    row=replay(j,paths,states,source,opts)
                    assert row['stop']['exact_longest_from_start']>=target
                    row.update(index=index,initial_word=int(init[j]),input_hex=source[:,j].astype(np.uint8).tobytes().hex())
                    records.append(row)
            return {}
        run('crc',(10,11,12),inspect_run=inspect,trace_inputs=(states,source,init))
    return dict(start=start,count=count,target=target,validation_streams=sample,records=records)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start',type=int,required=True)
    parser.add_argument('--count',type=int,required=True)
    parser.add_argument('--target',type=int,default=94)
    args=parser.parse_args()
    print(json.dumps(search(args.start,args.count,args.target),indent=2))
