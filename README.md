# Hash Detour

How much can a register change while a measurement stays fixed? Every bit in a 32-bit word can flip while its Hamming weight stays at 16. There are 601,080,390 distinct words with that same weight.

![Examples of 2, 8, 16 and 32 flips preserving the number of ones](figures/register_weight_flips.png)

This collection follows that question from SHA-256 round traces to bounded register edits and classical circuit simulation. The experiments use synthetic inputs.

## Start with the registers

```sh
docker build -t hash-detour .
docker run --rm --network none hash-detour
docker run --rm --network none hash-detour python experiments/sha256_disturbance.py
```

The default container command encodes a pair of 64-bit values into eight 32-bit registers. Each 16-bit payload digit selects a 20-bit codeword with ten ones. The sampler fills the remaining twelve bits uniformly among the patterns that restore the required word weight. The demo decodes every payload and checks every word against its weight immediately before the edit.

The trace experiment uses standard SHA-256. It flips one, four adjacent, or four scattered bits in a 32-byte input, compares the working state at successive rounds and checks the final digest against Python’s `hashlib`. Its three output columns report mean cosine similarity for the corresponding perturbations using signed bits (−1 and +1).

## Run the GPU experiments

The GPU image requires an NVIDIA GPU and a Docker runtime with CUDA support.

```sh
docker build -f Dockerfile.gpu -t hash-detour-gpu .
docker run --rm --gpus all --network none hash-detour-gpu
docker run --rm --gpus all --network none hash-detour-gpu python experiments/bench_wide_hybrid.py 64
docker run --rm --gpus all --network none hash-detour-gpu python experiments/wide_edit_replay.py 64
```

The default GPU command simulates semiclassical Shor order finding for 77. Pass `python experiments/local_shor_capacity.py --capacity` to run the memory-sized benchmark. It stores two complex64 buffers indexed by modular residue, reduces measurement probabilities in double precision, and checks any recovered factors. The largest target depends on available GPU memory.

For the independent-set circuit, the CPU enumerates feasible assignments and the GPU evolves the amplitudes of those assignments. Every mixer has a list of disjoint state pairs. The benchmark compares every final amplitude with a single-threaded C reference. Choose 64, 256, 512 or 1024 logical qubits. The replay command uses the saved seed log checksum and synthesizes selected register edits through the final gate. Edit replay and amplitude evolution are timed separately.

## Recorded runs

| Experiment | Measured result |
| --- | --- |
| Constrained 1,024-qubit circuit | Four groups of 256 mutually exclusive vertices, with conflicts between groups. The circuit evolved 1,062,705 feasible amplitudes through 2,048 layers. Warm GPU median 2.93 s, single-threaded C reference 21.17 s. |
| Direct GPU Shor simulation | Recovered 27,551 × 35,081 = 966,516,631 using 60 phase bits, in one shot taking 16.29 s. The run allocated 14.43 GiB of GPU buffers. |
| Full-precision random 2,048-bit input | A separate explicit sparse CPU experiment stopped at stage 24 of 4,096 with 16,777,216 live residues. It produced no complete shot or factor. |

The wide circuit benefits from its small feasible subspace. The Shor capacity experiment uses a direct amplitude simulator with a memory-sized semiprime and an independently chosen coprime base. These are classical simulations, and their timings depend on hardware, representation and workload. Machine-readable observations are in [results](results/).

## Follow the experiments

| Question | Experiment | Recorded evidence |
|---|---|---|
| How much of a second message survives as a constrained write stream grows? | [Side bits per write](experiments/streaming_side_bits.py) | [CRC lookahead replays and stopping writes](results/crc_record_twelve.json) |
| Can the simulator identify a smaller reachable space? | [Learning a basis for allowed flips](experiments/learn_flip_subspace.py) | [Packed and dense amplitude comparison](results/learned_flip_subspace.json) |
| Which representation fits a memory limit and still supports the requested readout? | [Bridge-depth selector](experiments/bridge_depth_selector.py) | [Held-out choices](results/bridge_depth_selection.json) and [live depth limits](results/bridge_depth_limits.json) |
| What happens to correlations when the active qubits move? | [Moving-window simulator](experiments/moving_bridge_window.py) | [Fixed-window controls](results/moving_bridge_controls.json) and [retired-site measurements](results/moving_bridge_probes.json) |

![Stored state size and runtime as an eight-pair window moves across two rings](figures/moving_bridge_window.png)

To replay a small moving-window circuit and check its full state against dense evolution, use the CPU image built above. The arguments specify 16 total qubits, a four-pair window, a one-pair shift, ordered visits, and a random seed.

```sh
docker run --rm --network none --cpus=1 --memory=768m --memory-swap=768m \
  -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 hash-detour \
  python experiments/moving_bridge_window.py case 16 4 1 scan 9037
```
