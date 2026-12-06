#!/bin/bash
# LUMI-C job: download data and train both tokenizers.
# Budget: 4 cores x <= 40 min = <= 2.7 CPU core hours.
# Memory is kept at 2 GB/core: asking for more is billed as extra cores on LUMI.
#SBATCH --job-name=fi-prepare
#SBATCH --account=project_TODO
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:40:00
#SBATCH --output=logs/prepare_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module use /appl/local/csc/modulefiles
module load pytorch
export HF_HOME=/scratch/project_TODO/$USER/hf_cache
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK   # threads used by the tokenizers library

srun python prepare_data.py --articles 20000 --seed 0
srun python train_tokenizers.py --vocab 16000 --seed 0
