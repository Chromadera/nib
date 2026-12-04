#!/usr/bin/env bash
# cache_ram_bench.sh — Reproducible HTTP benchmark of nib's host-RAM prompt cache (--cache-ram).
#
# For every slot count, with --cache-ram off and on, it starts `nib serve`, runs the scenarios of
# scripts/cache_ram_bench.py against it and stops the server; finally it writes a Markdown report
# (off vs on, slot counts side by side) next to the raw results:
#   <out>/report.md                    the tables to paste into a PR or NOTES.md
#   <out>/environment.txt              GPU, driver, ROCm / hipcc, OS, CPU / RAM, nib version, cmake flags
#   <out>/raw/*.jsonl                  one JSON line per request and per scenario summary
#   <out>/raw/status.txt              ok / FAILED line of every step
#   <out>/raw/serve-*.txt              server startup log of every configuration
#   <out>/raw/selftest-slots<N>.txt    (with --selftest) `nib selftest` per slot count
#
# Usage:
#   scripts/cache_ram_bench.sh --bin <nib> --model <gguf> [--mtp <safetensors>] [--mmproj <gguf>]
#       [--slots "1 2 4"] [--cache-ram <MiB>] [--no-cache-off] [--ctx <N>] [--kv-type q8_0|q4_1|q4_0]
#       [--sparse-pages <N>] [--serve-args "<extra nib serve args>"] [--port <18444>] [--wait <s>]
#       [--scenarios basic,scale,evict,multi,reason,stress,stall,mm,reset] [--doc-tokens 6000]
#       [--long-doc-tokens 0] [--n-conv 8] [--gen-tokens 256] [--repeat 1]
#       [--selftest] [--selftest-args "<extra nib selftest args, e.g. --kv-type q4_1>"] [--out <dir>]
#
# Examples:
#   # 20 GB card: VRAM-aware defaults (q4_1 KV, capped ctx) made explicit, long contexts, selftest too
#   scripts/cache_ram_bench.sh --bin build/nib --model models/Inkling-2-Mini-NVFP4-23.gguf \
#       --mtp models/mtp.safetensors --mmproj models/mmproj-Inkling-2-Mini-Q8_0.gguf \
#       --ctx 196608 --kv-type q4_1 --sparse-pages 224 --long-doc-tokens 32000 --selftest \
#       --out docs/rx7900xt/cache_ram_$(date +%F)
#
#   # 24 GB card: server defaults, 4 slots only, quick subset
#   scripts/cache_ram_bench.sh --bin build/nib --model models/Inkling-2-Mini-NVFP4-Mixed.gguf \
#       --mtp models/mtp.safetensors --slots "4" --scenarios basic,evict,multi,stall --out /tmp/cache_ram
#
# Python 3.8+ (standard library only) and a free TCP port on 127.0.0.1 are required. Inside a Docker
# container run it with `docker run --network host`. The GPU must be idle: other load on the card
# shows up directly in the timings.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$SCRIPT_DIR/cache_ram_bench.py"
PYTHON="${PYTHON:-python3}"

BIN="" MODEL="" MTP="" MMPROJ=""
SLOTS="1 2 4" CACHE_RAM="4096" CACHE_OFF=1
CTX="" KV_TYPE="" SPARSE="" SERVE_ARGS="" PORT=18444 WAIT=600
SCENARIOS="basic,scale,evict,multi,reason,stress,stall,mm,reset"
DOC_TOKENS=6000 LONG_TOKENS=0 N_CONV=8 GEN_TOKENS=256 REPEAT=1
SELFTEST=0 SELFTEST_ARGS="" OUT=""

usage() { sed -n '/^# Usage:/,/^#$/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }
ORIG_ARGS="$*"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --bin) BIN="$2"; shift 2 ;;
        --model) MODEL="$2"; shift 2 ;;
        --mtp) MTP="$2"; shift 2 ;;
        --mmproj) MMPROJ="$2"; shift 2 ;;
        --slots) SLOTS="$2"; shift 2 ;;
        --cache-ram) CACHE_RAM="$2"; shift 2 ;;
        --no-cache-off) CACHE_OFF=0; shift ;;
        --ctx) CTX="$2"; shift 2 ;;
        --kv-type) KV_TYPE="$2"; shift 2 ;;
        --sparse-pages) SPARSE="$2"; shift 2 ;;
        --serve-args) SERVE_ARGS="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --wait) WAIT="$2"; shift 2 ;;
        --scenarios) SCENARIOS="$2"; shift 2 ;;
        --doc-tokens) DOC_TOKENS="$2"; shift 2 ;;
        --long-doc-tokens) LONG_TOKENS="$2"; shift 2 ;;
        --n-conv) N_CONV="$2"; shift 2 ;;
        --gen-tokens) GEN_TOKENS="$2"; shift 2 ;;
        --repeat) REPEAT="$2"; shift 2 ;;
        --selftest) SELFTEST=1; shift ;;
        --selftest-args) SELFTEST_ARGS="$2"; shift 2 ;;
        --out) OUT="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

[[ -n "$BIN" && -n "$MODEL" ]] || { echo "ERROR: --bin and --model are required" >&2; usage >&2; exit 2; }
[[ -x "$BIN" ]] || { echo "ERROR: --bin '$BIN' is not executable" >&2; exit 2; }
[[ -f "$MODEL" ]] || { echo "ERROR: --model '$MODEL' not found" >&2; exit 2; }
[[ -f "$PY" ]] || { echo "ERROR: $PY not found next to this script" >&2; exit 2; }
command -v "$PYTHON" >/dev/null || { echo "ERROR: $PYTHON not found (set PYTHON=/path/to/python3)" >&2; exit 2; }
BIN="$(cd "$(dirname "$BIN")" && pwd)/$(basename "$BIN")"
MODEL="$(cd "$(dirname "$MODEL")" && pwd)/$(basename "$MODEL")"
[[ -n "$MTP" ]] && MTP="$(cd "$(dirname "$MTP")" && pwd)/$(basename "$MTP")"
[[ -n "$MMPROJ" ]] && MMPROJ="$(cd "$(dirname "$MMPROJ")" && pwd)/$(basename "$MMPROJ")"
OUT="${OUT:-$PWD/cache_ram_bench_$(date +%Y%m%d_%H%M)}"
RAW="$OUT/raw"
mkdir -p "$RAW"
STATUS="$RAW/status.txt"
: > "$STATUS"

SERVER_PID=""
stop_server() {
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill -TERM "$SERVER_PID" 2>/dev/null || true
        for _ in $(seq 1 50); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 0.1; done
        kill -KILL "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    SERVER_PID=""
}
trap stop_server EXIT

log() { echo "[cache_ram_bench $(date +%T)] $*"; }

collect_environment() {
    local cache
    cache="$(dirname "$BIN")/CMakeCache.txt"
    # best effort: a missing tool or a non-zero status must not abort the run
    (
        set +e +o pipefail
        {
            echo "# cache_ram_bench environment  ($(date -Is))"
            echo "## nib"; "$BIN" --version 2>&1 | head -3
            echo "## checkout"; (cd "$SCRIPT_DIR/.." && git log --format='%h %s' -1 2>/dev/null; git status --porcelain 2>/dev/null | head -5)
            echo "## cmake"; if [[ -f "$cache" ]]; then grep -E '^(CMAKE_BUILD_TYPE|GPU_TARGET|ROCM_PATH|CMAKE_EXE_LINKER_FLAGS|CMAKE_CXX_COMPILER):' "$cache"; else echo "(no CMakeCache.txt next to the binary)"; fi
            echo "## OS"; uname -srvm; grep -E '^(PRETTY_NAME|NAME)=' /etc/os-release 2>/dev/null
            echo "## CPU / RAM"; echo "$(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2-) | threads=$(nproc)"; free -g 2>/dev/null | sed -n '1,2p'
            echo "## GPU"; lspci 2>/dev/null | grep -i -E 'vga|display|3d'
            for c in rocm-smi /opt/rocm/bin/rocm-smi; do
                if command -v "$c" >/dev/null 2>&1; then "$c" --showproductname --showdriverversion --showvbios --showmeminfo vram 2>&1 | grep -v -E '^\s*$|====='; break; fi
            done
            command -v amd-smi >/dev/null 2>&1 && amd-smi metric 2>&1 | grep -v -i exception | head -16
            for c in rocminfo /opt/rocm/bin/rocminfo; do
                if command -v "$c" >/dev/null 2>&1; then "$c" 2>/dev/null | grep -E 'Marketing Name|Name: +gfx' | sort -u; break; fi
            done
            echo "## toolchain"
            for c in hipcc /opt/rocm/bin/hipcc; do
                if command -v "$c" >/dev/null 2>&1; then "$c" --version 2>&1 | grep -E 'HIP version|clang version'; break; fi
            done
            cmake --version 2>/dev/null | head -1; g++ --version 2>/dev/null | head -1; "$PYTHON" --version
            echo "## model"; ls -la "$MODEL" ${MTP:+"$MTP"} ${MMPROJ:+"$MMPROJ"}
            echo "## command"; echo "$0 $ORIG_ARGS"
        }
    ) > "$OUT/environment.txt" 2>&1 || true
}

# ---- server arguments shared by every configuration -----------------------------------------------
SERVE=(-m "$MODEL" --host 127.0.0.1 --port "$PORT")
[[ -n "$MTP" ]] && SERVE+=(--mtp "$MTP")
[[ -n "$MMPROJ" ]] && SERVE+=(--mmproj "$MMPROJ")
[[ -n "$CTX" ]] && SERVE+=(-c "$CTX")
[[ -n "$KV_TYPE" ]] && SERVE+=(--kv-type "$KV_TYPE")
[[ -n "$SPARSE" ]] && SERVE+=(--sparse-pages "$SPARSE")
read -r -a EXTRA <<< "$SERVE_ARGS"
[[ ${#EXTRA[@]} -gt 0 ]] && SERVE+=("${EXTRA[@]}")
MODES="on"; [[ "$CACHE_OFF" = 1 ]] && MODES="off on"

log "binary $BIN"; log "model $MODEL"; log "results $OUT"
collect_environment
FAILED=0

for S in $SLOTS; do
    for MODE in $MODES; do
        TAG="slots${S}-cache${MODE}"
        ARGS=("${SERVE[@]}" --slots "$S")
        [[ "$MODE" = on ]] && ARGS+=(--cache-ram "$CACHE_RAM")
        if "$PYTHON" "$PY" health --port "$PORT" >/dev/null 2>&1; then
            log "ERROR: something already answers /health on port $PORT (another nib?); use --port"
            echo "FAILED $TAG: port $PORT busy" >> "$STATUS"; FAILED=1; continue
        fi
        log "starting: $BIN serve ${ARGS[*]}"
        "$BIN" serve "${ARGS[@]}" > "$RAW/serve-$TAG.txt" 2>&1 &
        SERVER_PID=$!
        if ! "$PYTHON" "$PY" health --port "$PORT" --wait "$WAIT" > "$RAW/health-$TAG.json"; then
            log "server $TAG did not come up (see $RAW/serve-$TAG.txt)"; echo "FAILED $TAG: no /health" >> "$STATUS"
            stop_server; FAILED=1; continue
        fi
        if "$PYTHON" "$PY" run --port "$PORT" --out "$RAW" --tag "$TAG" --scenarios "$SCENARIOS" \
                --doc-tokens "$DOC_TOKENS" --long-doc-tokens "$LONG_TOKENS" --n-conv "$N_CONV" \
                --gen-tokens "$GEN_TOKENS" --repeat "$REPEAT"; then
            echo "ok $TAG" >> "$STATUS"
        else
            log "scenarios failed for $TAG"; echo "FAILED $TAG: scenarios" >> "$STATUS"; FAILED=1
        fi
        stop_server
        sleep 1
    done
done

if [[ "$SELFTEST" = 1 ]]; then
    for S in $SLOTS; do
        # `nib selftest` keeps its own defaults (q8_0 KV, no sparse pages), as in CONTRIBUTING.md:
        # pass e.g. --selftest-args "--kv-type q4_1 --sparse-pages 224" to mirror the server instead.
        ST=(selftest -m "$MODEL" --slots "$S")
        [[ -n "$MTP" ]] && ST+=(--mtp "$MTP")
        read -r -a SEXTRA <<< "$SELFTEST_ARGS"
        [[ ${#SEXTRA[@]} -gt 0 ]] && ST+=("${SEXTRA[@]}")
        log "selftest: $BIN ${ST[*]}"
        if "$BIN" "${ST[@]}" > "$RAW/selftest-slots$S.txt" 2>&1; then
            echo "exit=0" >> "$RAW/selftest-slots$S.txt"; echo "ok selftest-slots$S" >> "$STATUS"
        else
            echo "exit=$?" >> "$RAW/selftest-slots$S.txt"; echo "FAILED selftest-slots$S" >> "$STATUS"; FAILED=1
        fi
    done
fi

"$PYTHON" "$PY" report "$RAW" --markdown "$OUT/report.md" || { echo "FAILED report" >> "$STATUS"; FAILED=1; }
log "status:"; sed 's/^/  /' "$STATUS"
log "report: $OUT/report.md"
[[ "$FAILED" = 0 ]] || { log "some steps FAILED (see above)"; exit 1; }
