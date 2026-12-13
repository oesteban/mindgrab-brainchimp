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

source .venv/bin/activate
python -m brainchimp.train --finetune --valsite mcgill
