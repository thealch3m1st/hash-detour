"""Compare the same dense forward sweep on CPU and GPU with identical gates."""
import argparse
import ctypes
import json
import os
from time import perf_counter

import numpy as np
import torch

from dense_random_stress import gates,evolve,cpu_reference


def compare(n,lib):
    circuit=gates(n,12,67329)
    q,p,*weights=zip(*circuit)
    q,p=np.array(q,np.int32),np.array(p,np.int32)
    matrix=np.ascontiguousarray(np.array(weights,np.float32).T)
    size=1<<n
    state=np.full(size,2**(-n/2),np.complex64)
    start=perf_counter()
    lib(state.ctypes.data,size,q.ctypes.data,p.ctypes.data,matrix.ctypes.data,len(circuit))
    cpu_s=perf_counter()-start
    ids=np.arange(size) if n<=16 else np.random.default_rng(1205).integers(size,size=65536)
    probes=state[ids]
    if n<=16:
        assert abs(probes-cpu_reference(n,circuit)).max()<2e-6
    del state
    gpu=torch.empty((size,2),device='cuda',dtype=torch.float32)
    gpu[:,0].fill_(2**(-n/2))
    gpu[:,1].zero_()
    gpu_s=evolve(gpu,circuit)
    actual=gpu[torch.as_tensor(ids,device='cuda')].cpu().numpy().view(np.complex64).ravel()
    rms_relative=float(np.linalg.norm(probes-actual)/np.linalg.norm(probes))
    assert rms_relative<1e-4
    return dict(qubits=n,cpu_threads=int(os.environ['OMP_NUM_THREADS']),cpu_seconds=cpu_s,
                gpu_seconds=gpu_s,probed_amplitudes=len(ids),relative_l2_error=rms_relative)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('library')
    parser.add_argument('--qubits',type=int,default=30)
    args=parser.parse_args()
    kernel=ctypes.CDLL(args.library).dense_sweep
    kernel.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int]
    kernel.restype=None
    print(json.dumps([compare(16,kernel),compare(args.qubits,kernel)],indent=2))
