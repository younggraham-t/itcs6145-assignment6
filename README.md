# ITCS 6145/8145 — Parallel N-Body GPU Simulation

CUDA implementation and performance study of a direct $\mathcal{O}(N^2)$ gravitational N-body simulation using Störmer–Verlet (Leapfrog) integration across three progressive GPU implementations:

1. **`nbody-cuda-v1`** (`src/nbody_cuda_v1.cu`) — Naive global-memory baseline.
2. **`nbody-cuda-v2`** (`src/nbody_cuda_v2.cu`) — Shared-memory tiled kernel with `float4` AoS reads (`TILE` $\in \{64, 128, 256, 512\}$).
3. **`nbody-opt`** (`src/nbody_cuda_opt.cu`) — Optimized symmetry kernel featuring Newton's 3rd Law cyclic tile ownership, `__shfl_xor_sync` warp-butterfly reaction accumulation, compile-time register coarsening (`OPT_COARSE=4` or `2`), single-warp `if constexpr` fast path (`TILE=32`), SoA acceleration outputs (`ax/ay/az`), `__ldg`, `__launch_bounds__`, and `fmaf`/`rsqrtf`.

---

## Project Links & Deliverables

* **GitHub Repository:** https://github.com/younggraham-t/itcs6145-assignment6.git
* **Google Drive Deliverables Folder:** https://drive.google.com/drive/folders/17W7Dl3CZGWemKTb9YMveKk6DnEZj9PwV?usp=drive_link
* **Rendered 256K Animation (`gyoung22_sim256K.mp4`):** https://drive.google.com/file/d/1CyBwTUINSf9l6g3K1MfT9yUcdA8OJ0sp/view?usp=drive_link
* **256K Trajectory File (`opt-sim.nbod`):** https://drive.google.com/file/d/1fxCUlLXybLAf11Ufj2vJ5KzwM1J9J0lO/view?usp=drive_link

---

## Repository Structure

```text
.
├── Makefile                    # Builds v1, v2, opt, eval-energy + sweep/energy targets
├── src/
│   ├── common.cuh              # CLI parser, 72-byte .nbod I/O, drift/energy reductions
│   ├── nbody_cuda_v1.cu        # Naive CUDA baseline
│   ├── nbody_cuda_v2.cu        # Shared-memory tiled CUDA kernel
│   ├── nbody_cuda_opt.cu       # Newton's 3rd Law + warp-shuffle + coarsened kernel
│   └── eval_energy.cu          # Post-hoc GPU KE/PE/Total Energy evaluator for .nbod files
├── IC_gen/
│   ├── galaxy-16k.dat          # 16,384-particle development dataset
│   └── galaxy-256k.dat         # 262,144-particle benchmark dataset
├── vis_tools/
│   ├── render_trajectory.py    # Reference .nbod -> .mp4 renderer & validation script
│   ├── plot_sweep.py           # Parses sweep logs into runtime/GFLOP/speedup charts
│   └── plot_energy.py          # Plots energy_timeseries.csv
├── run_gpu.slurm               # Full TITAN RTX 600-step sweep + energy check + C=2 run
├── run_opt.slurm               # nbody-opt OPT_COARSE=4 vs 2 sweep on TITAN RTX
├── nsight.slurm                # Combined Nsight Compute (--set full) profiles on TITAN RTX
├── results/                    # Benchmark logs, Nsight outputs, plots, and CSVs
└── itcs_6145_8145_submission_assignment6/   # LaTeX report source and compiled PDF
```

---

## Build & Run Instructions

### Build Binaries
```bash
# Multi-architecture build (sm_60, sm_70, sm_75, sm_80 + PTX)
make all

# Native GPU build (recommended on compute node)
make clean && make all CUDA_ARCH=native

# Optional: build nbody-opt with coarsening factor C=2 instead of default C=4
make nbody-opt CUDA_ARCH=native OPT_COARSE=2
```

### Run Benchmarks & Energy Evaluation
```bash
# Run full parameter sweep across v1, v2, and opt (600 steps on galaxy-256k.dat)
make sweep SWEEP_STEPS=600 V1_BLOCKS="64 128 256 512"

# Evaluate exact GPU KE/PE/Total Energy across saved .nbod snapshots
make eval-energy CUDA_ARCH=native && make energy

# Individual run example
./nbody-opt --in IC_gen/galaxy-256k.dat --tile 32 --steps 600 --freq 10 --out results/opt-sim.nbod
```

### Slurm Jobs (Chained Safely to Avoid Binary Collisions)
```bash
jid=$(sbatch --parsable nsight.slurm) && sbatch --dependency=afterany:$jid run_gpu.slurm
```

### Visualization & Plotting
```bash
vis_tools/venv/bin/python vis_tools/plot_sweep.py results/sweep_titanrtx_26626.out
vis_tools/venv/bin/python vis_tools/plot_energy.py --from-csv --csv results/energy_timeseries.csv --out results/energy_timeseries.png
vis_tools/venv/bin/python vis_tools/render_trajectory.py results/opt-sim.nbod --out gyoung22_sim256K.mp4 --fps 30 --dpi 150 --subsample 30000
```

---

## Key Results (NVIDIA TITAN RTX, $N = 262{,}144$, 600 Steps)

| Variant | Best Config | 600-Step GPU Time | Effective Throughput | Speedup vs. Best `v1` | Rel. Energy Error |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `nbody-cuda-v1` | `BLOCK = 64` | 99.73 s | 8,268.85 GFLOP/s | 1.00x | 0.0022% |
| `nbody-cuda-v2` | `TILE = 64` | 76.22 s | 10,819.26 GFLOP/s | 1.31x | 0.0022% |
| `nbody-opt` (`C=4`) | `TILE = 32` | **54.68 s** | **15,080.24 GFLOP/s** | **1.82x** | 0.0022% |
| `nbody-opt` (`C=2`) | `TILE = 32` | 56.04 s | 14,714.51 GFLOP/s | 1.78x | 0.0022% |

*Single-launch Nsight Compute (`ncu --set full`) kernel durations:* `force_naive` (`B=256`) = **208.49 ms** (50% FP32 Roofline peak, L1/LSU queue stalled) $\rightarrow$ `force_tiled<64>` = **151.83 ms** (65% peak, FMA-bound) $\rightarrow$ `force_opt<32, 4>` = **108.39 ms** (`1.92x` faster than `v1`, `1.40x` faster than `v2`, 35.8% fewer executed instructions than `v2`).
