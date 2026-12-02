#!/usr/bin/env bash
#SBATCH --job-name=sr-prepare
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=1-00:00:00
set -euo pipefail
: "${TINYSR_PYTHON:?set the existing Python interpreter}"
: "${TINYSR_CAMPAIGN:?set the new campaign directory}"
: "${TINYSR_DATA:?set the existing prepared FFHQ bundle}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2
"$TINYSR_PYTHON" -m tinysr campaign assets --vgg "$TINYSR_CAMPAIGN/assets/vgg19.pth"
"$TINYSR_PYTHON" -u -m tinysr campaign audit --data "$TINYSR_DATA" --output "$TINYSR_CAMPAIGN/audit.json"
