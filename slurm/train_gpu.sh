#!/bin/bash
# LUMI-G job: train the model on one MI250X GCD.
# Hard time limit of 1 h, so a single job can never use more than ~1 GPU hour.
#SBATCH --job-name=fi-train
#SBATCH --account=project_TODO
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH --time=01:00:00
#SBATCH --output=logs/train_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module use /appl/local/csc/modulefiles
module load pytorch
export HF_HOME=/scratch/project_TODO/$USER/hf_cache
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
# Per-job MIOpen cache avoids lock problems on the shared file system.
export MIOPEN_USER_DB_PATH=/tmp/$USER-miopen-$SLURM_JOB_ID
export MIOPEN_CUSTOM_CACHE_DIR=$MIOPEN_USER_DB_PATH
mkdir -p "$MIOPEN_USER_DB_PATH"

srun python pretrain_tiny_llama.py --device cuda --tokenizer auto --steps 3000 --seed 0
