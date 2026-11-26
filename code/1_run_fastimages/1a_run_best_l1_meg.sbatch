#!/bin/bash
#SBATCH --job-name=best-l1
#SBATCH --output=/zi/home/simon.kern/slurmlogs/slurm_%x_%A-%a.out
#SBATCH --error=/zi/home/simon.kern/slurmlogs/slurm_%x_%A-%a.err
#SBATCH --time=05:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --array=1-60

source ~/zi_nextcloud/misc/setup_slurm.sh
# python of the env from requirements.txt (tdlm 0.5.3, code identical to the 0.5.2 used for the revision runs, soda);
# setup_slurm.sh activates the env `slurm`, which has no soda
PYTHON=~/.conda/envs/fastimages-v2/bin/python


# Calculate subject (1-30) and condition from array task ID
# Tasks 1-30: slow, Tasks 31-60: fast
SUBJECT_IDX=$(( (SLURM_ARRAY_TASK_ID - 1) % 30 + 1 ))
SUBJECT=$(printf "%02d" "${SUBJECT_IDX}")

# Condition: 'slow' for localizer images or 'fast' for sequence images
if [ "${SLURM_ARRAY_TASK_ID}" -le 30 ]; then
    CONDITION="slow"
else
    CONDITION="fast"
fi

# Run L1 grid search
# PYTHON_SCRIPT is set in setup_slurm.sh by replacing .sbatch with .py
"$PYTHON" "$PYTHON_SCRIPT" --subjects "$SUBJECT" --condition "$CONDITION" --overwrite
