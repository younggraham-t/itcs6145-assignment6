#!/bin/bash
# Slurm job for nbody-opt tile and coarsening sweep (OPT_COARSE=4 vs 2) on Titan RTX.
#SBATCH --job-name=nbody-opt-titanrtx
#SBATCH --partition=GPU
#SBATCH --gres=gpu:TitanRTX:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:30:00
#SBATCH --output=results/opt_titanrtx_%j.out

module load cuda 2>/dev/null     # <-- adjust to the cluster's CUDA module name
nvidia-smi

make clean && make nbody-opt CUDA_ARCH=native OPT_COARSE=4
make sweep-opt SWEEP_STEPS=600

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
