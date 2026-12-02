#!/usr/bin/env bash
# Re-run the correctness gates on the checked-out tree (the merged branch head), outside the
# staged A/B ladder: clean build, spill audit, kernel suites, selftest on every quant the box can
# load, then a parity diff of the selftest verdict/checksum lines against the captures in raw/.
# Output goes to $SCRATCH/final_*.txt; raw/final_checks.txt is assembled from those.
#
#   SCRATCH=<work> MODEL=<a.gguf> [MODEL2=<b.gguf>] scripts/final_checks.sh
#
# One GPU only (HIP_VISIBLE_DEVICES=0 pins the device): on a host with more than one device, a
# benchmark must never wander onto a card that is serving something else. Scratch goes on disk
# rather than /tmp, which may be tmpfs, and every run waits for MemAvailable >= MIN_AVAIL_GIB:
# a memory-starved host produces plausible-looking regressions instead of a crash.
set -uo pipefail
R=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
SCRATCH=${SCRATCH:?set SCRATCH to a disk-backed work dir}
DEPLOY=${DEPLOY:?set DEPLOY to the nib deployment root (the directory holding models/)}
MIN_AVAIL_GIB=${MIN_AVAIL_GIB:-12}
MODELS=("$DEPLOY/models/Inkling-2-Mini-NVFP4-23.gguf" "$DEPLOY/models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf")
[ -n "${MODEL:-}" ] && MODELS=("$MODEL" ${MODEL2:+"$MODEL2"})
COMMON="-c 262848 --kv-type q4_1 --sparse-pages 224"
export HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0
mkdir -p "$SCRATCH"
cd "$R" || exit 1

guard() {
  local a; a=$(awk '/MemAvailable/{printf "%d", $2/1048576}' /proc/meminfo)
  if [ "$a" -lt "$MIN_AVAIL_GIB" ]; then echo "ABORT: MemAvailable ${a} GiB < ${MIN_AVAIL_GIB}" >&2; exit 1; fi
  echo "# MemAvailable at start of $1: ${a} GiB"
}

{ echo "## build"; } > "$SCRATCH/final_build.txt"
cmake --build build -j4 >> "$SCRATCH/final_build.txt" 2>&1
echo "build exit=$?" >> "$SCRATCH/final_build.txt"
grep -c 'warning:' "$SCRATCH/final_build.txt" | sed 's/^/warning lines: /' >> "$SCRATCH/final_build.txt"
tail -1 "$SCRATCH/final_build.txt"

guard build-done
./scripts/spill_audit.sh build > "$SCRATCH/final_spill.txt" 2>&1
echo "spill exit=$?"; tail -1 "$SCRATCH/final_spill.txt"

./build/nib_kernel_test > "$SCRATCH/final_kernel_test.txt" 2>&1
echo "kernel_test exit=$?"
grep -c '^\[PASS\]' "$SCRATCH/final_kernel_test.txt" | sed 's/^/PASS lines: /'
grep -E '^\[FAIL\]|ALL [0-9]+ RDNA' "$SCRATCH/final_kernel_test.txt" || true

for M in "${MODELS[@]}"; do
  q=$(basename "$M" .gguf)
  guard "selftest-$q"
  ./build/nib selftest -m "$M" $COMMON > "$SCRATCH/final_selftest_$q.txt" 2>&1
  echo "selftest $q exit=$?"
  grep -E '^\[SELFTEST\]|^\[selftest\]|^\[FAIL\]' "$SCRATCH/final_selftest_$q.txt" | tail -6
done
sha256sum build/nib build/nib_kernel_test | cut -c1-12 | tr '\n' ' '; echo

# parity against the staged b3 captures: verdict lines, checksums, VRAM - timing lines excluded
for M in "${MODELS[@]}"; do
  q=$(basename "$M" .gguf)
  short=$([ "${q#*NVFP4}" != "$q" ] && echo nvfp4 || echo iq3s)
  ref=$R/docs/rx7900xt/matrix_roofline_2026-11-28/raw/selftest_${short}_b3.txt
  [ -f "$ref" ] || { echo "no b3 capture for $q, skipping parity"; continue; }
  if diff <(grep -E '^\[SELFTEST\]|^\[selftest\]|^\[verify\]|^\[gguf\] total VRAM' "$SCRATCH/final_selftest_$q.txt") \
           <(grep -E '^\[SELFTEST\]|^\[selftest\]|^\[verify\]|^\[gguf\] total VRAM' "$ref") > /dev/null; then
    echo "$q: verdict/checksum lines identical to $ref"
  else
    echo "$q: DIFFERS from $ref:"
    diff <(grep -E '^\[SELFTEST\]|^\[selftest\]|^\[verify\]|^\[gguf\] total VRAM' "$SCRATCH/final_selftest_$q.txt") \
         <(grep -E '^\[SELFTEST\]|^\[selftest\]|^\[verify\]|^\[gguf\] total VRAM' "$ref")
  fi
done
