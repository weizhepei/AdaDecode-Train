#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=200G
#SBATCH --gres=gpu:h100:8
#SBATCH --partition=pli-c
#SBATCH --time=10:00:00
#SBATCH --output=output_logs/new-70b-5e-3-epoch-50-norm-%j.out
#SBATCH --err=error_logs/new-70b-5e-3-epoch-50-norm-%j.err
#SBATCH --job-name=new-70b-5e-3-epoch-50-norm

source ~/.bashrc
conda activate pipedec
cd /scratch/tqf5qb/projects/PipeDec

ACCELERATE_LOG_LEVEL=info accelerate launch --config_file recipes/accelerate_configs/deepspeed_zero3_70b.yaml scripts/run_sft.py recipes/llama-3.1-instruct-70b/sft/config_full.yaml