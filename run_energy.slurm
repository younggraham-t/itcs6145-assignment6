#!/bin/bash
# Slurm job for evaluating exact KE/PE/Total Energy on GPU from saved .nbod trajectories.
#SBATCH --job-name=nbody-energy
#SBATCH --partition=GPU
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:05:00
#SBATCH --output=results/nbody-%j.out

module load cuda 2>/dev/null     # <-- adjust to the cluster's CUDA module name
nvidia-smi
make eval-energy CUDA_ARCH=native && make energy
