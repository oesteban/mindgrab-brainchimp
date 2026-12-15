#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1          # nb cpu
#SBATCH --gres=gpu:1        # nb gpu
#SBATCH --time=1-00:00      # max runtime (D-HH:MM)
#SBATCH --mem-per-cpu=8G
#SBATCH --nodelist=gpu2
#SBATCH --output=scripts/outputs/output-%x-%j.txt
#SBATCH --error=scripts/outputs/error-%x-%j.txt

cd ~/mindgrab-brainchimp
source ~/mindgrab-brainchimp/.venv/bin/activate

python -m brainchimp.train \
  --crop "$1" \
  --epochs "$2" \
  --frozens "$3" \
  --lr "$4" \
  --decay "$5" \
  --out "data/mindgrab_finetuned/$6"
