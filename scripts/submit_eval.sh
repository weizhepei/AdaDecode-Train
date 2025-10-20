#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:h100:1
#SBATCH --partition=pli-c
#SBATCH --time=8:00:00
#SBATCH --output=output_logs/vllm-%j.out
#SBATCH --err=error_logs/vllm-%j.err

source ~/.bashrc
conda activate handbook-llama31
cd /scratch/gpfs/DANQIC/ym0081/PipeDec/scripts/

python eval_sft.py