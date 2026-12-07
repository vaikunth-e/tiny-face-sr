#!/usr/bin/env bash
# run one fine-tuning arm and save complete state when the allocation warns
set -uo pipefail
python_exe=${TINYSR_PYTHON:?set the training interpreter}
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export OPENBLAS_NUM_THREADS=1
study=$1
action=$2
if [[ "$action" == screen ]]; then
    exec "$python_exe" -u -m tinysr.training.quality_study screen --study "$study" --device cuda
fi
child=''
warning=0
forward_warning() {
    warning=1
    if [[ -n "$child" ]]; then kill -USR1 "$child" 2>/dev/null || true; fi
}
trap forward_warning USR1
"$python_exe" -u -m tinysr.training.quality_study train --study "$study" --arm "$action" --device cuda &
child=$!
while true; do
    wait "$child"
    code=$?
    if [[ $warning -eq 1 && $code -gt 128 ]]; then warning=0; continue; fi
    if kill -0 "$child" 2>/dev/null; then continue; fi
    break
done
if [[ $code -eq 75 ]]; then
    # explicit user stop requests remain stopped instead of creating a restart loop
    if [[ -f "$study/runs/$action/stop.request" ]]; then exit 0; fi
    scontrol requeue "$SLURM_JOB_ID" || exit 75
    exit 0
fi
exit "$code"
