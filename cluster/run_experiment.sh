#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
name=${1:?Run ID required}; mode=${2:-full}
[[ "$mode" == full || "$mode" == pilot || "$mode" == resume ]] || exit 2
row=$(awk -F '\t' -v id="$name" 'NR>1 && $1==id {print}' cluster/experiments.tsv)
[[ -n "$row" && "$row" != *$'\n'* ]] || { echo "Unknown/duplicate run: $name" >&2; exit 2; }
IFS=$'\t' read -r name preset arch epochs seed placement source <<< "$row"
root=${SQRET_OUTPUT:-outputs/stage2/training}
log=${SQRET_LOG:-outputs/stage2/experimental_logs}
mkdir -p "$log" "$root"
extra=(); warmup=5
if [[ "${SQRET_CHANNELS_LAST:-0}" == 1 ]]; then
    extra+=(--channels-last)
fi
if [[ "$preset" != - ]]; then extra+=(--experiment "$preset"); fi
if [[ "$source" != - ]]; then extra+=(--global-checkpoint "$root/$source/last.pt"); fi
if [[ "$mode" == pilot ]]; then
    name="pilot_$name"; epochs=2; warmup=1; extra+=(--pilot --pilot-batches 8)
elif [[ "$mode" == resume ]]; then
    [[ -s "$root/$name/last.pt" && ! -e "$root/$name/metrics.json" ]] || { echo 'No incomplete checkpoint to resume' >&2; exit 1; }
    extra+=(--resume)
fi
exec 9>"$log/$name.lock"; flock -n 9 || { echo "Already running: $name" >&2; exit 1; }
if [[ "$mode" != resume && ( -e "$root/$name" || -e "$log/$name.log" ) ]]; then
    echo "Existing output/log: $name; refusing overwrite" >&2; exit 1
fi
python -u -m src.stage2.train --root "${SQRET_DATA:-sl2026-retina-set-c}" \
    --splits "${SQRET_SPLITS:-outputs/stage2/cv_splits.npz}" --output "$root" \
    --run-name "$name" --architecture "$arch" --loss coral --fold 0 --seed "$seed" \
    --size 448 --epochs "$epochs" --warmup "$warmup" --batch-size 32 --workers "${SQRET_WORKERS:-4}" \
    --backbone-lr 1e-4 --head-lr 1e-3 --weight-decay 1e-4 --clip-norm 50 \
    --ema-decay .999 --ema-warmup --class-weighting sqrt --head-norm none --augmentation strong \
    --amp bf16 --eval-every 2 "${extra[@]}" 2>&1 | tee -a "$log/$name.log"
