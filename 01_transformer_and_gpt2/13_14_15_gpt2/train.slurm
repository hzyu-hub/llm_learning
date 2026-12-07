#!/bin/bash
#SBATCH --job-name=gpt2-test
#SBATCH --account=def-dayem_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h100_1g.10gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=gpt2-%j.out

set -euo pipefail

cd "$HOME/llm_learning/01_transformer_and_gpt2/13_14_15_gpt2"

module load StdEnv/2023 python/3.11
source "$HOME/venv/bin/activate"

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

srun python -B -u GPT-2.py \
  --device cuda \
  --steps 400 \
  --eval-interval 100 \
  --checkpoint love_example_checkpoint.pt \
  --prompt "I love" \
  --generate 200
