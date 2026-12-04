#!/usr/bin/env bash
# reuse completed campaign outputs in a separately deployed source checkout
set -euo pipefail
: "${TINYSR_PYTHON:?set the campaign Python interpreter}"
: "${TINYSR_SOURCE_CAMPAIGN:?set the original campaign directory}"
: "${TINYSR_CAMPAIGN:?set a new campaign directory for this submission wave}"
: "${TINYSR_DATA:?set the prepared originals directory}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
source_campaign=$(realpath "$TINYSR_SOURCE_CAMPAIGN")
export TINYSR_CAMPAIGN=$(realpath -m "$TINYSR_CAMPAIGN")
if [[ "$source_campaign" == "$TINYSR_CAMPAIGN" ]]; then
    echo 'Choose a separate continuation output directory'
    exit 1
fi
if [[ $# -eq 0 ]]; then echo 'Pass the objective node identifiers to submit'; exit 1; fi
options=(--partition="${TINYSR_PARTITION:-gpu-highvram}")
if [[ -n "${TINYSR_CONSTRAINT:-}" ]]; then options+=(--constraint="$TINYSR_CONSTRAINT"); fi
if [[ -n "${TINYSR_ACCOUNT:-}" ]]; then options+=(--account="$TINYSR_ACCOUNT"); fi
arguments=(--plan "$source_campaign/plan.json" --root "$TINYSR_CAMPAIGN/runs"
    --source-root "$source_campaign/runs" --data "$TINYSR_DATA"
    --audit "$source_campaign/audit.json" --vgg "$source_campaign/assets/vgg19.pth"
    --original "$source_campaign/original_8x.pt" --open-ended --nodes "$@")
if [[ -f "$TINYSR_CAMPAIGN/launch.txt" ]]; then
    cat "$TINYSR_CAMPAIGN/launch.txt"
    echo 'This wave has a launch receipt; inspect its jobs before retrying'
    exit 0
fi
# validate every source before queueing the preflight or dispatcher
"$TINYSR_PYTHON" -m tinysr campaign submit "${arguments[@]}" "${options[@]}" --dry-run
mkdir -p "$TINYSR_CAMPAIGN"
cp "$source_campaign/plan.json" "$TINYSR_CAMPAIGN/plan.json"
preflight=$(sbatch --parsable "${options[@]}" --job-name=sr-preflight \
    --gpus=1 --cpus-per-task=4 --mem=48G --time=01:00:00 \
    --chdir="$PWD" --output="$TINYSR_CAMPAIGN/preflight-%j.log" \
    scripts/campaign.slurm --preflight "$source_campaign/plan.json" \
    "$source_campaign/assets/vgg19.pth" "$TINYSR_CAMPAIGN/preflight")
preflight=${preflight%%;*}
printf 'preflight=%s\n' "$preflight" > "$TINYSR_CAMPAIGN/launch.txt"
# shell-quote each argument so paths survive the scheduler's wrap shell
printf -v dispatch '%q ' "$TINYSR_PYTHON" -m tinysr campaign submit \
    "${arguments[@]}" "${options[@]}"
submission=$(sbatch --parsable --partition=cpu --cpus-per-task=1 --mem=4G \
    --time=00:30:00 --dependency="afterok:$preflight" --job-name=sr-submit \
    --chdir="$PWD" --output="$TINYSR_CAMPAIGN/submit-%j.log" --wrap="$dispatch")
printf 'submit=%s\n' "${submission%%;*}" >> "$TINYSR_CAMPAIGN/launch.txt"
cat "$TINYSR_CAMPAIGN/launch.txt"
