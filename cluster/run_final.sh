#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
name=${1:?Run ID required}
mode=${2:-full}
[[ "$mode" == full || "$mode" == resume ]] || exit 2
row=$(awk -F '\t' -v id="$name" 'NR>1 && $1==id {print}' cluster/final_experiments.tsv)
[[ -n "$row" && "$row" != *$'\n'* ]] || { echo "Unknown/duplicate run: $name" >&2; exit 2; }
IFS=$'\t' read -r name preset loss fold weighting lr <<< "$row"
root=outputs/stage2/training_final
log=outputs/stage2/experimental_logs_final
mkdir -p "$root" "$log"
exec 9>"$log/$name.lock"; flock -n 9 || exit 1
extra=()
if [[ "$mode" == resume ]]; then
    [[ -s "$root/$name/last.pt" && ! -e "$root/$name/metrics.json" ]] || exit 1
    extra+=(--resume)
else
    [[ ! -e "$root/$name" && ! -e "$log/$name.log" ]] || { echo "Existing output/log: $name" >&2; exit 1; }
fi
python -u -m src.stage2.train --root "${SQRET_DATA:-sl2026-retina-set-c}" \
    --splits "${SQRET_SPLITS:-outputs/stage2/cv_splits.npz}" --output "$root" \
    --run-name "$name" --architecture global --experiment "$preset" --loss "$loss" --fold "$fold" --seed 42 \
    --size 448 --epochs 30 --warmup 5 --batch-size 32 --workers "${SQRET_WORKERS:-10}" \
    --backbone-lr "$lr" --head-lr 1e-3 --weight-decay 1e-4 --clip-norm 50 \
    --ema-decay .999 --ema-warmup --class-weighting "$weighting" --head-norm none --augmentation strong \
    --amp bf16 --channels-last --eval-every 2 "${extra[@]}" 2>&1 | tee -a "$log/$name.log"
