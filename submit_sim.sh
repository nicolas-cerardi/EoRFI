#!/bin/bash
#SBATCH --job-name=nufft_rfi
##ps_estimate nufft_rfi sat_sampling
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --partition=normal
#SBATCH --gres=gpu:1
#SBATCH --time=3:00:00
#SBATCH --output=logs/nufft_rfi-%j.out
#SBATCH --error=logs/nufft_rfi-%j.out

eval "$(micromamba shell hook --shell bash)"

micromamba activate tabsim-finufft
echo "Starting time: $(date +'%Hh%Mm%Ss')"
export CUDA_VISIBLE_DEVICES=1
#nvidia-smi

# python scripts/make_satcat.py $1

# python scripts/run_tabsim.py $1

python scripts/make_imagecube.py $1

python scripts/make_ps.py $1

echo "Ending time: $(date +'%Hh%Mm%Ss')"
