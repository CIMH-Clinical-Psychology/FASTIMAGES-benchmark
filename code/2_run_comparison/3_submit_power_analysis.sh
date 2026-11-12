#!/bin/bash
# Submit all power analysis sbatch jobs (signflip + cluster for TDLM and SODA)
# Usage: bash 3_submit_power_analysis.sh

set -e
cd "$(dirname "$0")"

echo "Submitting TDLM signflip..."
sbatch 3a_tdlm_power_analysis_signflip.sbatch

echo "Submitting TDLM cluster..."
sbatch 3a_tdlm_power_analysis_cluster.sbatch

echo "Submitting SODA signflip..."
sbatch 3b_soda_power_analysis_signflip.sbatch

echo "Submitting SODA cluster..."
sbatch 3b_soda_power_analysis_cluster.sbatch

echo "Submitting SODA ttest combined..."
sbatch 3b_soda_power_analysis_ttest_combined.sbatch

echo "All jobs submitted."
