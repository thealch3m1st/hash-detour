"""Enumerate feasible sets on CPU and simulate the same circuit in that basis on GPU."""

import numpy as np
import torch
import triton
import triton.language as tl



@triton.jit
def _phase(amp, factors, count, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    valid = i < count
    re = tl.load(amp + 2*i, valid, other=0.)
    im = tl.load(amp + 2*i+1, valid, other=0.)
    c = tl.load(factors + 2*i, valid, other=0.)
    s = tl.load(factors + 2*i+1, valid, other=0.)
    tl.store(amp + 2*i, re*c - im*s, valid)
    tl.store(amp + 2*i+1, re*s + im*c, valid)


@triton.jit
def _rotate_pairs(amp, pairs, angles, count, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    valid = i < count
    # Each pair is disjoint within this gate, so both outputs can update in place.
    a = 2 * tl.load(pairs + 2*i, valid, other=0)
    b = 2 * tl.load(pairs + 2*i+1, valid, other=0)
    ar = tl.load(amp+a, valid, other=0.)
    ai = tl.load(amp+a+1, valid, other=0.)
    br = tl.load(amp+b, valid, other=0.)
    bi = tl.load(amp+b+1, valid, other=0.)
    c, s = tl.load(angles), tl.load(angles+1)
    tl.store(amp+a, c*ar+s*bi, valid)
    tl.store(amp+a+1, c*ai-s*br, valid)
    tl.store(amp+b, c*br+s*ai, valid)
    tl.store(amp+b+1, c*bi-s*ar, valid)


class HybridCircuit:
    def __init__(self, values, pairs, layers):
        self.layers = layers
        self.amp = torch.zeros((len(values), 2), device="cuda", dtype=torch.float64)
        self.pairs = [torch.as_tensor(np.column_stack((a, b)).astype(np.int32), device="cuda")
                      for a, b in pairs]
        self.phases = {g: torch.as_tensor(np.exp(-1j*np.pi*g*values/16).view(np.float64), device="cuda")
                       for g in {g for g, _ in layers}}
        self.rotations = {b: torch.as_tensor(np.array([np.cos(b*np.pi/32), np.sin(b*np.pi/32)]), device="cuda")
                          for b in {b for _, b in layers}}
        self.graphs = {}
        # Warm compilation and the CUDA stream before capturing reusable layers.
        self.launch_layer(*layers[0])
        torch.cuda.synchronize()
        for key in dict.fromkeys(layers):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self.launch_layer(*key)
            self.graphs[key] = graph

    def launch_layer(self, gamma, beta):
        block = 128
        size = self.amp.shape[0]
        _phase[(triton.cdiv(size, block),)](self.amp, self.phases[gamma], size, block)
        for pair in self.pairs:
            n = pair.shape[0]
            _rotate_pairs[(triton.cdiv(n, block),)](self.amp, pair, self.rotations[beta], n, block)

    def run(self):
        self.amp.zero_()
        self.amp[0, 0] = 1.
        for key in self.layers:
            self.graphs[key].replay()
        return self.amp.cpu().numpy().view(np.complex128).ravel()
