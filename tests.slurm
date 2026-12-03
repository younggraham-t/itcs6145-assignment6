#!/bin/bash
# Example Slurm job for running the examples on a GPU node.
# Adjust the partition name and module line to match your cluster.
#SBATCH --job-name=cuda-examples
#SBATCH --partition=GPU
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=01:00:00
#SBATCH --output=results/nbody-%j.out

module load cuda 2>/dev/null     # <-- adjust to the cluster's CUDA module name
nvidia-smi
make clean && make all CUDA_ARCH=native && make sweep SWEEP_STEPS=200 SWEEP_IC=IC_gen/galaxy-16k.dat
