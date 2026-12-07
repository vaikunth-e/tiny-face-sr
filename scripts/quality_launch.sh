#!/usr/bin/env bash
# hold old submissions, request checkpoint pauses, then queue CPU study preparation
set -euo pipefail
: "${TINYSR_PYTHON:?set the existing training interpreter}"
: "${TINYSR_WORKSPACE:?set the TinySR workspace}"
: "${TINYSR_SOURCE_CAMPAIGN:?set the original campaign directory}"
: "${TINYSR_QUALITY_STUDY:?set a new quality study directory}"
: "${TINYSR_PAUSE_RECEIPT:?set a new pause receipt filename}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
# check prerequisites before holding work that is already making progress
"$TINYSR_PYTHON" - <<'PY'
import importlib.util
import os
from pathlib import Path

for name in ("torch", "numpy", "PIL"):
    if importlib.util.find_spec(name) is None:
        raise SystemExit("The training environment is missing " + name)
campaign = Path(os.environ["TINYSR_SOURCE_CAMPAIGN"])
for relative in ("audit.json", "runs/small_8_gan/best_lpips.pt",
                 "assets/vgg19.pth", "assets/alexnet.pth", "assets/lpips_alex.pth"):
    if not (campaign / relative).is_file():
        raise SystemExit("Missing existing campaign input: " + str(campaign / relative))
if Path(os.environ["TINYSR_QUALITY_STUDY"]).exists():
    raise SystemExit("The study directory already exists; inspect its receipts before retrying")
PY
if squeue --me -h -o '%j' | grep -q '^sr-q-'; then
    echo 'Another quality job is queued or running; inspect it before another launch'
    exit 1
fi
setup_receipt="${TINYSR_QUALITY_STUDY}.setup-job"
if [[ -e "$setup_receipt" || -e "$TINYSR_QUALITY_STUDY/launch.json" ]]; then
    echo 'This launch already has a receipt; inspect its jobs before retrying'
    exit 1
fi
if [[ ! -e "$TINYSR_PAUSE_RECEIPT" ]]; then
    "$TINYSR_PYTHON" -m tinysr.training.priority_jobs pause \
        --workspace "$TINYSR_WORKSPACE" --receipt "$TINYSR_PAUSE_RECEIPT" --apply
fi
options=(--partition=cpu --cpus-per-task=2 --mem=8G --time=01:00:00)
if [[ -n "${TINYSR_ACCOUNT:-}" ]]; then options+=(--account="$TINYSR_ACCOUNT"); fi
job=$(sbatch --parsable "${options[@]}" --job-name=sr-q-setup --chdir="$PWD" \
    --output="${TINYSR_QUALITY_STUDY}-setup-%j.log" scripts/quality_prepare.slurm)
printf '%s\n' "${job%%;*}" > "$setup_receipt"
cat "$setup_receipt"
