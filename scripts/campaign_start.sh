#!/usr/bin/env bash
# queue asset preparation, CUDA verification and the dependent training dispatcher
set -euo pipefail
: "${TINYSR_PYTHON:?set the existing Python interpreter}"
: "${TINYSR_DATA:?set the existing prepared FFHQ data directory}"
: "${TINYSR_CAMPAIGN:?set a new campaign directory}"
: "${TINYSR_ORIGINAL:?set the completed original 8x best.pt}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export TINYSR_CAMPAIGN=$(realpath -m "$TINYSR_CAMPAIGN")
export TINYSR_DATA=$(realpath "$TINYSR_DATA")
mkdir -p "$TINYSR_CAMPAIGN"
if [[ -f "$TINYSR_CAMPAIGN/launch.txt" ]]; then
    printf 'This campaign already has a launch receipt; inspect these jobs rather than submitting twice:\n'
    cat "$TINYSR_CAMPAIGN/launch.txt"
    exit 0
fi
"$TINYSR_PYTHON" - <<'PY'
import os
from tinysr.models.face_inference import load_predictor
_, identity = load_predictor(os.environ['TINYSR_ORIGINAL'], 'cpu')
if (identity['scale'], identity['channels'], identity['blocks'], identity['architecture']) != (8,64,16,'residual'):
    raise ValueError('Use the completed 64-channel, 16-block original 8x checkpoint')
print('Original checkpoint verified; saved epoch', identity['checkpoint_epoch'])
PY
if [[ ! -f "$TINYSR_CAMPAIGN/plan.json" ]]; then
    "$TINYSR_PYTHON" -m tinysr campaign plan --output "$TINYSR_CAMPAIGN/plan.json"
fi
if [[ -f "$TINYSR_CAMPAIGN/original_8x.pt" ]]; then
    cmp "$TINYSR_ORIGINAL" "$TINYSR_CAMPAIGN/original_8x.pt"
else
    cp "$TINYSR_ORIGINAL" "$TINYSR_CAMPAIGN/original_8x.pt"
fi
options=(--partition="${TINYSR_PARTITION:-gpu-highvram}")
if [[ -n "${TINYSR_CONSTRAINT:-}" ]]; then options+=(--constraint="$TINYSR_CONSTRAINT"); fi
if [[ -n "${TINYSR_ACCOUNT:-}" ]]; then options+=(--account="$TINYSR_ACCOUNT"); fi
# reject an unsupported five-day resource request before queueing the preparation chain
sbatch --test-only "${options[@]}" --time=5-00:00:00 --gpus=1 --cpus-per-task=4 --mem=48G scripts/campaign.slurm --probe
prepare=$(sbatch --parsable --output="$TINYSR_CAMPAIGN/prepare-%j.log" scripts/campaign_prepare.slurm)
prepare=${prepare%%;*}
printf 'prepare=%s\n' "$prepare" >> "$TINYSR_CAMPAIGN/launch.txt"
preflight=$(sbatch --parsable "${options[@]}" --dependency="afterok:$prepare" --job-name=sr-preflight \
    --gpus=1 --cpus-per-task=4 --mem=48G --time=01:00:00 \
    --output="$TINYSR_CAMPAIGN/preflight-%j.log" scripts/campaign.slurm --preflight \
    "$TINYSR_CAMPAIGN/plan.json" "$TINYSR_CAMPAIGN/assets/vgg19.pth" "$TINYSR_CAMPAIGN/preflight")
preflight=${preflight%%;*}
printf 'preflight=%s\n' "$preflight" >> "$TINYSR_CAMPAIGN/launch.txt"
controller=$(sbatch --parsable --dependency="afterok:$preflight" --output="$TINYSR_CAMPAIGN/submit-%j.log" \
    scripts/campaign_submit.slurm "${options[@]}")
controller=${controller%%;*}
printf 'submit=%s\n' "$controller" >> "$TINYSR_CAMPAIGN/launch.txt"
cat "$TINYSR_CAMPAIGN/launch.txt"
