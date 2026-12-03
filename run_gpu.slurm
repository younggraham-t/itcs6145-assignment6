#!/bin/bash
# Slurm job for full Titan RTX benchmark sweep (v1, v2, opt C=4, opt C=2) + energy check.
#SBATCH --job-name=nbody-sweep-titanrtx
#SBATCH --partition=GPU
#SBATCH --gres=gpu:TitanRTX:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=01:30:00
#SBATCH --output=results/sweep_titanrtx_%j.out

module load cuda 2>/dev/null     # <-- adjust to the cluster's CUDA module name
nvidia-smi

# 1. Full v1 + v2 + opt (OPT_COARSE=4 default; T=512 uses C=2) sweep + .nbod snapshots
make clean && make all CUDA_ARCH=native
make sweep SWEEP_STEPS=600 V1_BLOCKS="64 128 256 512"

# 2. Evaluate exact KE/PE/E timeseries on GPU from the saved .nbod files
make eval-energy CUDA_ARCH=native && make energy

# 3. Coarsening comparison: rebuild nbody-opt with OPT_COARSE=2 (no .nbod overwrite)
echo ""
echo "================================================================"
echo "  Coarsening Comparison: nbody-opt (OPT_COARSE=2)"
echo "================================================================"
rm -f nbody-opt
make nbody-opt CUDA_ARCH=native OPT_COARSE=2
for t in 32 64 128 256; do
    echo ""
    echo "--- Running nbody-opt (C=2) with TILE=$t ---"
    ./nbody-opt --in IC_gen/galaxy-256k.dat --steps 600 --tile $t --no-out --quiet || exit 1
done
