#!/bin/bash
set -euo pipefail

INPUT_ROOT="/mnt/data/hapq/sea-raft_ivr/datasets/LayeredFlow/syn"
OUTPUT_ROOT="/mnt/data/hapq/sea-raft_ivr/datasets/LayeredFlow_extra/syn"
SCRIPT="/mnt/data/hapq/mvinverse/inference.py"

TMP_ROOT=$(mktemp -d)
trap 'rm -rf "$TMP_ROOT"' EXIT
for dir in "$INPUT_ROOT"/*/; do
    [ -d "$dir" ] || continue
    scene=$(basename "$dir")
    out_dir="$OUTPUT_ROOT/$scene"
    tmp_dir="$TMP_ROOT/$scene"
    mkdir -p "$out_dir" "$tmp_dir"
    echo "Processing LayeredFlow/syn/$scene"
    while IFS= read -r -d '' img; do
        ln -s "$img" "$tmp_dir/$(basename "$img")"
    done < <(find "$dir" -maxdepth 1 -type f \( \
        -name '*_frame0_l.png' -o \
        -name '*_frame0_r.png' -o \
        -name '*_frame1_l.png' -o \
        -name '*_frame1_r.png' \
    \) -print0 | sort -z)
    python "$SCRIPT" --data_path "$tmp_dir" --save_path "$out_dir" --chunk_size 4
    rm -rf "$tmp_dir"
done

echo "LayeredFlowSyn albedo generation completed."
