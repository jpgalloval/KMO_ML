#!/bin/bash
#SBATCH --job-name=KMO_ML_3D
#SBATCH --partition=filaCPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=168:00:00
#SBATCH --output=ML_%j.out
#SBATCH --error=ML_%j.err

BASE="$HOME/KMO_ML"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export LOKY_MAX_CPU_COUNT=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

cd "$BASE/code/include" || exit 1

apptainer exec "$BASE/code/ML.sif" \
    python regressoes3.py \
    --matrix "$BASE/data/raw/X_train.csv" \
    --y "$BASE/data/raw/y_train.txt" \
    --regressors "$BASE/code/include/regressors4_hKMO.json" \
    --output "$BASE/data/clean/results_3D"
