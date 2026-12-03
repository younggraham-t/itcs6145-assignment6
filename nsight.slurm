#!/bin/bash
# Slurm job for combined Nsight Compute (--set full) profiles on Titan RTX.
#SBATCH --job-name=nbody-ncu-titanrtx
#SBATCH --partition=GPU
#SBATCH --gres=gpu:TitanRTX:1
#SBATCH --mem=16G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:15:00
#SBATCH --output=results/ncu_titanrtx_%j.out

module load cuda 2>/dev/null
mkdir -p "$HOME/ncu_tmp"
export TMPDIR="$HOME/ncu_tmp"
nvidia-smi

make clean && make all CUDA_ARCH=native OPT_COARSE=4

echo "================================================================"
echo "  NCU Profile 1/5: nbody-cuda-v1 (BLOCK=256)"
echo "================================================================"
ncu --kernel-name force_naive --launch-skip 1 --launch-count 1 --set full \
    ./nbody-cuda-v1 --in IC_gen/galaxy-256k.dat --block 256 --steps 2 --no-out --quiet

echo "================================================================"
echo "  NCU Profile 2/5: nbody-cuda-v2 (TILE=64)"
echo "================================================================"
ncu --kernel-name force_tiled --launch-skip 1 --launch-count 1 --set full \
    ./nbody-cuda-v2 --in IC_gen/galaxy-256k.dat --tile 64 --steps 2 --no-out --quiet

echo "================================================================"
echo "  NCU Profile 3/5: nbody-opt (TILE=32, OPT_COARSE=4)"
echo "================================================================"
ncu --kernel-name force_opt --launch-skip 1 --launch-count 1 --set full \
    ./nbody-opt --in IC_gen/galaxy-256k.dat --tile 32 --steps 2 --no-out --quiet

echo "================================================================"
echo "  NCU Profile 4/5: nbody-opt (TILE=64, OPT_COARSE=4)"
echo "================================================================"
ncu --kernel-name force_opt --launch-skip 1 --launch-count 1 --set full \
    ./nbody-opt --in IC_gen/galaxy-256k.dat --tile 64 --steps 2 --no-out --quiet

rm -f nbody-opt
make nbody-opt CUDA_ARCH=native OPT_COARSE=2

echo "================================================================"
echo "  NCU Profile 5/5: nbody-opt (TILE=32, OPT_COARSE=2)"
echo "================================================================"
ncu --kernel-name force_opt --launch-skip 1 --launch-count 1 --set full \
    ./nbody-opt --in IC_gen/galaxy-256k.dat --tile 32 --steps 2 --no-out --quiet
