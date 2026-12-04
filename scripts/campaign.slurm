#!/usr/bin/env bash
# run one campaign node and preserve its Slurm identity across time-limit pauses
set -uo pipefail
if [[ "${1:-}" == '--probe' ]]; then exit 0; fi
python_exe=${TINYSR_PYTHON:?set TINYSR_PYTHON to the campaign environment interpreter}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ "${1:-}" == '--preflight' ]]; then
    "$python_exe" -u -m tinysr campaign preflight --plan "$2" --vgg "$3" --output "$4" --device cuda
    exit $?
fi
child=''
warning=0
forward_warning() {
    warning=1
    if [[ -n "$child" ]]; then kill -USR1 "$child" 2>/dev/null || true; fi
}
trap forward_warning USR1
extra=()
# keep compatibility with the older positional epoch argument
if [[ -n "${8:-}" && "$8" != --* ]]; then
    extra=(--until-epoch "$8")
    set -- "${@:1:7}" "${@:9}"
fi
plan=$1 node=$2 root=$3 data=$4 audit=$5 vgg=$6 original=$7
shift 7
extra+=("$@")
"$python_exe" -u -m tinysr campaign run --plan "$plan" --node "$node" --root "$root" \
    --data "$data" --audit "$audit" --vgg "$vgg" --original "$original" --device cuda "${extra[@]}" &
child=$!
# a trapped warning can interrupt wait before Python has saved its checkpoint
while true; do
    wait "$child"
    code=$?
    if [[ $warning -eq 1 && $code -gt 128 ]]; then warning=0; continue; fi
    if kill -0 "$child" 2>/dev/null; then continue; fi
    break
done
if [[ $code -eq 75 ]]; then
    printf 'Saved training pause; requesting continuation of job %s\n' "$SLURM_JOB_ID"
    scontrol requeue "$SLURM_JOB_ID" || exit 75
    exit 0
fi
exit "$code"
