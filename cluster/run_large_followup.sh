#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
name=${1:?Run ID required}
mode=${2:-full}
[[ "$mode" == full || "$mode" == resume ]] || exit 2
row=$(awk -F '\t' -v id="$name" 'NR>1 && $1==id {print}' cluster/large_followup.tsv)
[[ -n "$row" && "$row" != *$'\n'* ]] || { echo "Unknown/duplicate run: $name" >&2; exit 2; }
IFS=$'\t' read -r name preset loss <<< "$row"
root=outputs/stage2/training_large
log=outputs/stage2/experimental_logs_large
mkdir -p "$root" "$log"
exec 9>"$log/$name.lock"; flock -n 9 || exit 1
# No cluster-specific quota guard. Ensure adequate disk space before running.
extra=()
if [[ "$mode" == resume ]]; then
    [[ -s "$root/$name/last.pt" && ! -e "$root/$name/metrics.json" ]] || exit 1
    extra+=(--resume)
else
    [[ ! -e "$root/$name" && ! -e "$log/$name.log" ]] || { echo "Existing output/log: $name" >&2; exit 1; }
fi
python -u -m src.stage2.train --root "${SQRET_DATA:-sl2026-retina-set-c}" \
    --splits "${SQRET_SPLITS:-outputs/stage2/cv_splits.npz}" --output "$root" \
    --run-name "$name" --architecture global --experiment "$preset" --loss "$loss" --fold 0 --seed 42 \
    --size 448 --epochs 40 --warmup 5 --batch-size 16 --workers "${SQRET_WORKERS:-10}" \
    --backbone-lr 1e-5 --head-lr 1e-3 --weight-decay 1e-4 --clip-norm 50 \
    --ema-decay .999 --ema-warmup --class-weighting sqrt --head-norm none --augmentation strong \
    --amp bf16 --channels-last --eval-every 4 --save-every 5 "${extra[@]}" 2>&1 | tee -a "$log/$name.log"

python -u -m src.stage2.compact_large "$root/$name" --discard-resume
