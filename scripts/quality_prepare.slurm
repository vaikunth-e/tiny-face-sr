#!/usr/bin/env bash
# wait for verified safe pauses on a CPU allocation, then freeze inputs and launch GPUs
set -euo pipefail
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
deadline=$((SECONDS + 1500))
until "$TINYSR_PYTHON" -m tinysr.training.priority_jobs status --receipt "$TINYSR_PAUSE_RECEIPT"; do
    if (( SECONDS >= deadline )); then
        echo 'Pause verification timed out; old jobs remain held; inspect the receipt and logs'
        exit 1
    fi
    sleep 30
done
extra=()
if [[ -n "${TINYSR_QUALITY_UPDATES:-}" ]]; then extra+=(--updates "$TINYSR_QUALITY_UPDATES"); fi
"$TINYSR_PYTHON" -u -m tinysr.training.quality_study prepare-campaign \
    --study "$TINYSR_QUALITY_STUDY" --source-campaign "$TINYSR_SOURCE_CAMPAIGN" \
    "${extra[@]}"
bash scripts/quality_study_start.sh
