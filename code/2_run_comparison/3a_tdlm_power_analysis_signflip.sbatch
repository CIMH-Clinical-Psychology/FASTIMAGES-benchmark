#!/bin/bash
#SBATCH --job-name=tdlm_signflip_power
#SBATCH --output=/zi/home/simon.kern/slurmlogs/slurm_%x_%A-%a.out
#SBATCH --error=/zi/home/simon.kern/slurmlogs/slurm_%x_%A-%a.err
#SBATCH --time=12:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=8
#SBATCH --array=2-90

source ~/zi_nextcloud/misc/setup_slurm.sh
# python of the pinned env of requirements.txt (tdlm 0.5.2, soda), as in the revision runs;
# setup_slurm.sh activates the env `slurm`, which has no soda
PYTHON=~/.conda/envs/fastimages-v2/bin/python

N_SAMPLES=$SLURM_ARRAY_TASK_ID

"$PYTHON" 3a_tdlm_power_analysis_signflip.py --max_trials 64 --n_samples $N_SAMPLES
