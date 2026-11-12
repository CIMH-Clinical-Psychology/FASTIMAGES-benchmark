#!/bin/bash
#SBATCH --job-name=soda_falsealarm
#SBATCH --output=/zi/home/simon.kern/slurmlogs/slurm_%x_%A-%a.out
#SBATCH --error=/zi/home/simon.kern/slurmlogs/slurm_%x_%A-%a.err
#SBATCH --time=2:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=8
#SBATCH --array=2-36

source ~/zi_nextcloud/misc/setup_slurm.sh

N_SAMPLES=$SLURM_ARRAY_TASK_ID

python 6b_soda_FA_analysis.py --max_trials 32 --n_samples $N_SAMPLES
