#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=200G
#SBATCH --gres=gpu:h100:4
#SBATCH --partition=gpu
#SBATCH --time=8:00:00
#SBATCH --output=output_logs/new-8b-5e-3-epoch-50-norm-%j.out
#SBATCH --err=error_logs/new-8b-5e-3-epoch-50-norm-%j.err
#SBATCH --job-name=new-8b-5e-3-epoch-50-norm

source ~/.bashrc
conda activate handbook
cd /p/llmresearch/tqf5qb/projects/AdaDecode-Train

ACCELERATE_LOG_LEVEL=info accelerate launch --config_file recipes/accelerate_configs/deepspeed_zero3.yaml scripts/run_sft.py recipes/llama-3.1-instruct-8b/sft/config_full.yaml