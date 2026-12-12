#!/bin/bash
#SBATCH --partition=standard
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#
# One array task of one stage of a setup or experiment file, submitted by scripts/launch.sh (which exports
# GROUP, SERIES and STAGE; the array index is the task).





set -euo pipefail

module purge
module load julia/1.10.10
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export JULIA_NUM_THREADS=1
export JULIA_NUM_PRECOMPILE_TASKS=2         # parallel precompilation of many jobs deadlocked once (10-24)

TASK="${SLURM_ARRAY_TASK_ID:-0}"

echo "Host $(hostname) | ${GROUP} / ${SERIES} | stage ${STAGE} | task ${TASK}"
julia --project=. scripts/run.jl "$GROUP" "$SERIES" "$STAGE" "$TASK"
