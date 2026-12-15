#!/bin/bash
#SBATCH --job-name=finetune
#SBATCH --nodes=1
#SBATCH --ntasks=1          # nb cpu
#SBATCH --gres=gpu:1        # nb gpu
#SBATCH --time=1-00:00      # max runtime (D-HH:MM)
#SBATCH --mem-per-cpu=8G
#SBATCH --nodelist=gpu2
#SBATCH --output=scripts/outputs/output-finetune.txt
#SBATCH --error=scripts/outputs/error-finetune.txt

cd ~/mindgrab-brainchimp
source ~/mindgrab-brainchimp/.venv/bin/activate

python -m brainchimp.train \
  --finetune \
  --valsite mcgill \
  --batchsize 1 \
  --crop 160 \
  --epochs 25 \
  --frozens 5 \
  --lr 1e-4 \
  --decay 1e-4 \
  --out data/mindgrab_finetuned/v1.0.0
