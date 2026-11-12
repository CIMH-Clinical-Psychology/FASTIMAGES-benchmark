#!/bin/bash
#SBATCH --job-name=tdlm_stateperm_falsealarm
#SBATCH --output=/zi/home/simon.kern/slurmlogs/slurm_%x_%A-%a.out
#SBATCH --error=/zi/home/simon.kern/slurmlogs/slurm_%x_%A-%a.err
#SBATCH --time=12:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=8
#SBATCH --array=2-30

source ~/zi_nextcloud/misc/setup_slurm.sh

N_SAMPLES=$SLURM_ARRAY_TASK_ID

python 5d_tdlm_FA_analysis_stateperm.py --max_trials 64 --n_samples $N_SAMPLES
