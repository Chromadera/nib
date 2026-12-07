#!/usr/bin/env bash
# usage: speedtest-restore.sh <nib> <tag> <models dir> <text file> <out dir>
#
# Six conversations of ~24k tokens round-robin on 4 slots, 3 rounds, 350-token answers, --cache-ram on:
# rounds 2 and 3 of every conversation are host-cache restores, so the decode speed of restored turns
# can be read from the server log ("[serve] chat sync ... gen=N in M ms (X tok/s[, MTP])").
#
# Same convtest.py, prompts and shape as the RX 7900 XTX speed test in
# docs/rx7900xtx/cache_ram_prod-gsq_mtp-restore_2026-12-03/raw/speedtest/, with the configuration of a
# 20 GB card (NVFP4-23 model, q4_1 KV, sparse pages 224) and --cache-ram 8192 (6 x 24k-token entries
# plus their shadows do not fit the 4 GiB used elsewhere in this folder).
set -uo pipefail
BIN="$1"; TAG="$2"; MODELS="$3"; TEXT="$4"; OUT="$5"; PORT=18445
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$OUT"
"$BIN" serve -m "$MODELS/Inkling-2-Mini-NVFP4-23.gguf" --mtp "$MODELS/mtp.safetensors" \
  --mmproj "$MODELS/mmproj-Inkling-2-Mini-Q8_0.gguf" --model-name inkling-2-mini --slots 4 -c 196608 \
  --kv-type q4_1 --sparse-pages 224 --cache-ram 8192 --host 127.0.0.1 --port "$PORT" \
  > "$OUT/speedtest-$TAG.serverlog.txt" 2>&1 &
PID=$!
trap 'kill "$PID" 2>/dev/null' EXIT
for _ in $(seq 1 300); do
  curl -sf "localhost:$PORT/health" >/dev/null 2>&1 && break
  sleep 1
done
curl -sf "localhost:$PORT/health" >/dev/null 2>&1 || { echo "no health"; tail -20 "$OUT/speedtest-$TAG.serverlog.txt"; exit 1; }
ASK="Escribe un resumen detallado de unas 250 palabras." \
ASK2="Amplia el resumen con otras 250 palabras sobre aspectos no mencionados." MAXTOK=350 \
  python3 "$HERE/convtest.py" "http://localhost:$PORT/v1/chat/completions" 6 60000 3 "$TEXT" \
  > "$OUT/speedtest-$TAG.requests.txt" 2>&1
curl -s "localhost:$PORT/health" > "$OUT/speedtest-$TAG.health.json"
kill "$PID" 2>/dev/null; wait "$PID" 2>/dev/null
echo "speedtest $TAG done: $(grep -c 'chat sync' "$OUT/speedtest-$TAG.serverlog.txt") requests logged"
