#!/usr/bin/env bash
#SBATCH --job-name=face-sr
#SBATCH --partition=gpu-highvram
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --output=face-sr-%j.log

set -euo pipefail
: "${TINYSR_PYTHON:?Set the absolute training-environment Python path}"
: "${TINYSR_DATA:?Set the staged face-pair directory}"
: "${TINYSR_OUTPUT:?Set one persistent training-output directory}"
export OMP_NUM_THREADS=4
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

# forward the scheduler warning to the owned child, preserving its last checkpoint
child=""
trap 'if [[ -n "$child" ]]; then kill -USR1 "$child" 2>/dev/null || true; fi' USR1
"$TINYSR_PYTHON" -u -m tinysr face-sr run \
    --data "$TINYSR_DATA" --output "$TINYSR_OUTPUT" \
    --device cuda --epochs-per-job 300 &
child=$!
set +e
wait "$child"
status=$?
# a trapped signal can interrupt wait before the Python process has exited
if kill -0 "$child" 2>/dev/null; then
    wait "$child"
    status=$?
fi
exit "$status"
