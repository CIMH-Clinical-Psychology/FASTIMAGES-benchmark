#!/bin/bash
#SBATCH --job-name=tdlm_rest_betas
#SBATCH --output=/zi/home/simon.kern/slurmlogs/slurm_%x_%A-%a.out
#SBATCH --error=/zi/home/simon.kern/slurmlogs/slurm_%x_%A-%a.err
#SBATCH --time=01:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=8
#SBATCH --array=1-30

source ~/zi_nextcloud/misc/setup_slurm.sh

SUBJECT=$(printf "%02d" "${SLURM_ARRAY_TASK_ID}")

python 5a_precompute_resting_state_betas.py --subjects $SUBJECT
