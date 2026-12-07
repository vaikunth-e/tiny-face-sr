#!/usr/bin/env bash
# submit a frozen teacher screen and four matched fine-tuning arms
set -euo pipefail
: "${TINYSR_PYTHON:?set the training interpreter}"
: "${TINYSR_QUALITY_STUDY:?set the frozen quality study directory}"
: "${TINYSR_PAUSE_RECEIPT:?set the verified priority pause receipt}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
study=$(realpath "$TINYSR_QUALITY_STUDY")
if [[ -e "$study/launch.json" ]]; then
    echo 'A launch receipt exists; inspect it before submitting again'
    exit 1
fi
# this helper performs scheduler reads only and refuses an unverified pause
"$TINYSR_PYTHON" -m tinysr.training.priority_jobs status --receipt "$TINYSR_PAUSE_RECEIPT"
options=(--partition="${TINYSR_PARTITION:-gpu-highvram}" --gpus=1 --cpus-per-task=4 --mem=48G)
if [[ -n "${TINYSR_ACCOUNT:-}" ]]; then options+=(--account="$TINYSR_ACCOUNT"); fi
if [[ -n "${TINYSR_CONSTRAINT:-}" ]]; then options+=(--constraint="$TINYSR_CONSTRAINT"); fi
"$TINYSR_PYTHON" -m tinysr.training.quality_submit --study "$study" \
    --time "${TINYSR_QUALITY_TIME:-5-00:00:00}" "${options[@]}"
