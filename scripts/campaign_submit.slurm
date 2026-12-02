#!/usr/bin/env bash
#SBATCH --job-name=sr-submit
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
set -euo pipefail
: "${TINYSR_PYTHON:?set the existing Python interpreter}"
: "${TINYSR_CAMPAIGN:?set the campaign directory}"
: "${TINYSR_DATA:?set the existing prepared FFHQ bundle}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
"$TINYSR_PYTHON" -u -m tinysr campaign submit --plan "$TINYSR_CAMPAIGN/plan.json" \
    --root "$TINYSR_CAMPAIGN/runs" --data "$TINYSR_DATA" --audit "$TINYSR_CAMPAIGN/audit.json" \
    --vgg "$TINYSR_CAMPAIGN/assets/vgg19.pth" --original "$TINYSR_CAMPAIGN/original_8x.pt" "$@"
