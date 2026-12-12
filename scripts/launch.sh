#!/bin/bash
#
# Submit the tasks of a setup or experiment file as SLURM array jobs (from the repo root):
#
#   bash scripts/launch.sh <group> <series> --list              every stage and task (numbered from 0)
#   bash scripts/launch.sh <group> <series> <stage> [tasks]     one stage, all tasks or e.g. 3 / 1-5
#   bash scripts/launch.sh <group> <series> all                 every stage, chained: a stage waits for the one it needs
#                                                               (experiments: training -> weather + timing, climate NOT included)
#
#   <group> <series>    setup OBLW, setup ABR                    -> scripts/setup/<series>.jl
#                       exp_D 02_NLW_BiRNN_relflux_offline       -> scripts/experiments/<group>/<series>.jl
#
# Examples:
#   bash scripts/launch.sh setup OBLW all                                   # every switched on step of the setup
#   bash scripts/launch.sh exp_D 02_NLW_BiRNN_relflux_offline training
#   bash scripts/launch.sh exp_D 02_NLW_BiRNN_relflux_offline weather 1-5
#   bash scripts/launch.sh exp_D 02_NLW_BiRNN_relflux_offline climate 5
#
# Environment (optional): AFTER=<jobid> makes the first submitted stage wait for that job





set -euo pipefail

USAGE="Usage: bash scripts/launch.sh <group> <series> --list | <stage> [tasks] | all"
GROUP=${1:?$USAGE}
SERIES=${2:?$USAGE}
STAGE=${3:?$USAGE}
TASKS=${4:-}

# The file must exist
if [[ "$GROUP" == "setup" ]]; then FILE="scripts/setup/$SERIES.jl"; else FILE="scripts/experiments/$GROUP/$SERIES.jl"; fi
[[ -f "$FILE" ]] || { echo "No file $FILE" >&2; exit 1; }


# Plan of the file: one line "PLAN <stage> <number of tasks> <stage it waits for or ->" per stage
echo "Reading the plan of $FILE ..."
LISTING=$(julia --project=. scripts/run.jl "$GROUP" "$SERIES" --list)

if [[ "$STAGE" == "--list" ]]; then
    echo "$LISTING" | sed -n '/^PLAN /,$p'
    exit 0
fi

PLAN=$(echo "$LISTING" | grep '^PLAN ' || true)
[[ -n "$PLAN" ]] || { echo "No stages in $FILE (setup: switch steps on in RUN)" >&2; exit 1; }



# Submit one stage, prints the job id: submit <stage> <array> [dependency job id]
submit() {
    local stage=$1 array=$2 dep=${3:-}
    local job="${GROUP}_${SERIES}_${stage}"
    local dep_arg=()
    [[ -n "$dep" ]] && dep_arg=(--dependency="afterok:$dep" --kill-on-invalid-dep=yes)

    mkdir -p slurm_logs
    sbatch --parsable \
           --job-name="$job" \
           --array="$array" \
           ${dep_arg[@]+"${dep_arg[@]}"} \
           --export=ALL,GROUP="$GROUP",SERIES="$SERIES",STAGE="$stage" \
           --output="slurm_logs/${job}_%A_%a.out" \
           --error="slurm_logs/${job}_%A_%a.err" \
           scripts/submit.sh
}



if [[ "$STAGE" == "all" ]]; then

    # Every stage in order, each waits for the stage it needs (job ids by stage name)
    #   - experiments: without climate (long, only for a shortlist: submit it explicitly)
    declare -A IDS
    while read -r _ stage n after; do
        [[ "$GROUP" != "setup" && "$stage" == "climate" ]] && { echo "Skipped climate (submit it explicitly)"; continue; }
        dep=${AFTER:-}
        [[ "$after" != "-" ]] && dep=${IDS[$after]}
        IDS[$stage]=$(submit "$stage" "0-$((n-1))" "$dep")
        echo "Submitted $stage | tasks 0-$((n-1)) | job ${IDS[$stage]}${dep:+ (after $dep)}"
    done <<< "$PLAN"

else

    # One stage: the given tasks, or all of them
    N=$(echo "$PLAN" | awk -v s="$STAGE" '$2 == s {print $3}')
    [[ -n "$N" ]] || { echo "No stage $STAGE in $FILE - stages: $(echo "$PLAN" | awk '{print $2}' | tr '\n' ' ')" >&2; exit 1; }
    ARRAY=${TASKS:-0-$((N-1))}
    ID=$(submit "$STAGE" "$ARRAY" "${AFTER:-}")
    echo "Submitted $STAGE | tasks $ARRAY | job $ID${AFTER:+ (after $AFTER)}"
fi
