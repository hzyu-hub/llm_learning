#!/bin/bash
#SBATCH --job-name=gpt2-shakespeare
#SBATCH --account=def-dayem_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h100_1g.10gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=gpt2-shakespeare-%j.out

set -euo pipefail

cd "$HOME/llm_learning/02_gpt2_training/17_training_tricks"

module load StdEnv/2023 python/3.11
source "$HOME/venv/bin/activate"

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

srun python -B -u Training_loop.py \
  --device cuda \
  --steps 10000 \
  --eval-interval 200 \
  --checkpoint shakespeare_adamw_grouped.pt \
  --generate 500
