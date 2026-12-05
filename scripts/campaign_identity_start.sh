#!/usr/bin/env bash
# prepare shared identity assets, check CUDA, then submit independent comparison jobs
set -euo pipefail
: "${TINYSR_PYTHON:?set the isolated identity-study Python interpreter}"
: "${TINYSR_SOURCE_CAMPAIGN:?set the completed original campaign directory}"
: "${TINYSR_CAMPAIGN:?set a new identity-study output directory}"
: "${TINYSR_DATA:?set the existing prepared originals directory}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export OPENBLAS_NUM_THREADS=1
source_campaign=$(realpath "$TINYSR_SOURCE_CAMPAIGN")
export TINYSR_CAMPAIGN=$(realpath -m "$TINYSR_CAMPAIGN")
if [[ "$source_campaign" == "$TINYSR_CAMPAIGN" ]]; then
    echo 'Choose a new identity-study output directory'
    exit 1
fi
options=(--partition="${TINYSR_PARTITION:-gpu-highvram}")
cpu_options=()
if [[ -n "${TINYSR_CONSTRAINT:-}" ]]; then options+=(--constraint="$TINYSR_CONSTRAINT"); fi
if [[ -n "${TINYSR_ACCOUNT:-}" ]]; then
    options+=(--account="$TINYSR_ACCOUNT")
    cpu_options+=(--account="$TINYSR_ACCOUNT")
fi
if [[ "${1:-}" == '--prepare' ]]; then
    "$TINYSR_PYTHON" -u -m tinysr campaign identity-assets --output "$TINYSR_CAMPAIGN/identity_assets"
    "$TINYSR_PYTHON" -u -m tinysr campaign identity-plan \
        --source "$source_campaign" --output "$TINYSR_CAMPAIGN" \
        --assets "$TINYSR_CAMPAIGN/identity_assets" --weight "${TINYSR_IDENTITY_WEIGHT:-0.05}"
    exit 0
fi
if [[ "${1:-}" == '--submit' ]]; then
    "$TINYSR_PYTHON" -u -m tinysr campaign submit \
        --plan "$TINYSR_CAMPAIGN/plan.json" --root "$TINYSR_CAMPAIGN/runs" \
        --data "$TINYSR_DATA" --audit "$source_campaign/audit.json" \
        --vgg "$source_campaign/assets/vgg19.pth" --original "$source_campaign/original_8x.pt" \
        --open-ended "${options[@]}"
    exit 0
fi
if [[ -f "$TINYSR_CAMPAIGN/launch.txt" ]]; then
    cat "$TINYSR_CAMPAIGN/launch.txt"
    echo 'This study has a launch receipt; inspect its jobs before retrying'
    exit 0
fi
mkdir -p "$TINYSR_CAMPAIGN"
script="$PWD/scripts/campaign_identity_start.sh"
# preparation copies checkpoints and downloads recognizers, never dataset images
prepare=$(sbatch --parsable --partition=cpu --cpus-per-task=4 --mem=8G \
    --time=08:00:00 --job-name=sr-iat-prepare --chdir="$PWD" \
    --output="$TINYSR_CAMPAIGN/prepare-%j.log" \
    "${cpu_options[@]}" "$script" --prepare)
prepare=${prepare%%;*}
printf 'prepare=%s\n' "$prepare" > "$TINYSR_CAMPAIGN/launch.txt"
preflight=$(sbatch --parsable "${options[@]}" --gpus=1 --cpus-per-task=4 --mem=48G \
    --time=02:00:00 --job-name=sr-iat-preflight --dependency="afterok:$prepare" \
    --chdir="$PWD" --output="$TINYSR_CAMPAIGN/preflight-%j.log" \
    scripts/campaign.slurm --preflight "$TINYSR_CAMPAIGN/plan.json" \
    "$source_campaign/assets/vgg19.pth" "$TINYSR_CAMPAIGN/preflight")
preflight=${preflight%%;*}
printf 'preflight=%s\n' "$preflight" >> "$TINYSR_CAMPAIGN/launch.txt"
submit=$(sbatch --parsable --partition=cpu --cpus-per-task=1 --mem=4G \
    --time=00:30:00 --job-name=sr-iat-submit --dependency="afterok:$preflight" \
    --chdir="$PWD" --output="$TINYSR_CAMPAIGN/submit-%j.log" \
    "${cpu_options[@]}" "$script" --submit)
printf 'submit=%s\n' "${submit%%;*}" >> "$TINYSR_CAMPAIGN/launch.txt"
cat "$TINYSR_CAMPAIGN/launch.txt"
