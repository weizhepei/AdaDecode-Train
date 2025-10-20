#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=200G
#SBATCH --gres=gpu:h100:4
#SBATCH --constraint=gpupod
#SBATCH --partition=gpu
#SBATCH --time=10:00:00
#SBATCH --output=output_logs/new-34b-5e-3-epoch-50-norm-%j.out
#SBATCH --err=error_logs/new-34b-5e-3-epoch-50-norm-%j.err
#SBATCH --job-name=new-34b-5e-3-epoch-50-norm

source ~/.bashrc
conda activate pipedec
cd /scratch/tqf5qb/projects/PipeDec

ACCELERATE_LOG_LEVEL=info accelerate launch --config_file recipes/accelerate_configs/deepspeed_zero3_34b.yaml scripts/run_sft.py recipes/codellama-34b-instruct-hf/sft/config_full.yaml
