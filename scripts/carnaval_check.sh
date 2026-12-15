#!/bin/bash
#SBATCH --job-name=carnaval_check
#SBATCH --nodes=1
#SBATCH --ntasks=1          # nb cpu
#SBATCH --gres=gpu:1        # nb gpu
#SBATCH --time=0-10:00      # max runtime (D-HH:MM)
#SBATCH --mem-per-cpu=1G
#SBATCH --nodelist=gpu2
#SBATCH --output=scripts/outputs/output.txt
#SBATCH --error=scripts/outputs/error.txt

source .venv/bin/activate

echo -e "-------------- NIVIDIA CHECK --------------"
nvidia-smi

echo -e "\n\n-------------- CUDA CHECK --------------"
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

echo -e "\n\n-------------- PYTEST CHECK --------------"
pytest -q
