#!/bin/bash
#SBATCH --partition=filaCPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=168:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

set -e

BASE="$HOME/KMO_ML"
MODEL="$1"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export LOKY_MAX_CPU_COUNT=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

cd "$BASE/code/include"

apptainer exec "$BASE/code/ML.sif" \
    python regressoes3.py \
    --matrix "$BASE/data/raw/X_train.csv" \
    --y "$BASE/data/raw/y_train.txt" \
    --regressors "$BASE/code/include/grids/${MODEL}.json" \
    --output "$BASE/data/clean/results_3D_${MODEL}"
