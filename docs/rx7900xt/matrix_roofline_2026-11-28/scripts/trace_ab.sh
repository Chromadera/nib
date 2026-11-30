#!/usr/bin/env bash
# rocprofv3 kernel trace of one `nib` binary at one --ubatch: the input to
# scripts/agg_trace_ab.py (the kernel table in NOTES.md section 10.1).
#
#   BIN=<nib binary> MODEL=<model.gguf> [UBATCH=512] [OUT=trace_ub512] scripts/trace_ab.sh
set -u
MODEL=${MODEL:?set MODEL to the gguf path}
BIN=${BIN:?set BIN to the nib binary to trace}
UBATCH=${UBATCH:-512}
OUT=${OUT:-trace_ub${UBATCH}}
COMMON="-c 262848 --kv-type q4_1 --sparse-pages 224"
ROCPROF=$(ls -d /opt/rocm*/bin/rocprofv3 2>/dev/null | head -1)
[ -x "$ROCPROF" ] || { echo "rocprofv3 not found under /opt/rocm*"; exit 1; }

rm -rf "$OUT"
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 "$ROCPROF" --kernel-trace -f csv -d "$OUT" -o t -- \
    env HIP_VISIBLE_DEVICES=0 "$BIN" bench -m "$MODEL" $COMMON \
    --ubatch "$UBATCH" -p 8192 -n 8 -r 1 -d 0 > "${OUT}_run.log" 2>&1
csv=$(ls "$OUT"/*.csv 2>/dev/null | head -1)
[ -n "$csv" ] || { echo "no CSV produced; see ${OUT}_run.log"; exit 1; }
md5sum "$csv"
echo "csv=$csv"
