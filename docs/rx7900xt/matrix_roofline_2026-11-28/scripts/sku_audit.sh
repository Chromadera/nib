#!/usr/bin/env bash
# Per-SKU code-object audit: compile one HIP source for each RDNA target and read the
# register / LDS / spill facts back out of the resulting code object. This is what backs
# the SKU portability table in NOTES.md section 9 - the claim is that allocation is
# identical across gfx1100/1101/1102/1103 (and that gfx1200/1201 compile cleanly), so the
# evidence has to be read off each target's object, not asserted.
#
#   scripts/sku_audit.sh [source.hip]      (default: src/kernels_wmma_prefill.hip)
set -u
R=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
SRC=${1:-src/kernels_wmma_prefill.hip}
case "$SRC" in /*) : ;; *) SRC="$R/$SRC" ;; esac   # accept an absolute path (e.g. another worktree)
BIN=$(ls -d /opt/rocm*/llvm/bin /opt/rocm*/lib/llvm/bin 2>/dev/null | head -1)
HIPCC=$(ls -d /opt/rocm*/bin/hipcc 2>/dev/null | head -1)
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT

printf '%-10s %8s %8s %8s %9s %9s %9s\n' target kernels maxVGPR maxSGPR maxLDS sSpill vSpill
for tgt in gfx1100 gfx1101 gfx1102 gfx1103 gfx1200 gfx1201; do
  if ! "$HIPCC" -x hip --offload-arch="$tgt" -I "$R/include" -c "$SRC" -o "$W/f.o" >"$W/cc.log" 2>&1; then
    printf '%-10s COMPILE FAILED: %s\n' "$tgt" "$(tail -1 "$W/cc.log")"
    continue
  fi
  "$BIN/llvm-objcopy" --dump-section .hip_fatbin="$W/fat.bin" "$W/f.o" 2>/dev/null
  "$BIN/clang-offload-bundler" -type=o -unbundle -input="$W/fat.bin" \
      -targets="host-x86_64-unknown-linux-gnu-,hip-amdgcn-amd-amdhsa--${tgt}" \
      -output="$W/h.o" -output="$W/d.o" >/dev/null 2>&1
  if [ ! -s "$W/d.o" ]; then printf '%-10s failed to unbundle\n' "$tgt"; continue; fi
  "$BIN/llvm-readobj" --notes "$W/d.o" > "$W/n.txt" 2>/dev/null
  g() { grep -o "\.$1: *[0-9]*" "$W/n.txt" | awk "{if (\$2>m) m=\$2} END {print m+0}"; }
  s() { grep -o "\.$1: *[0-9]*" "$W/n.txt" | awk '{s+=$2} END {print s+0}'; }
  printf '%-10s %8s %8s %8s %9s %9s %9s\n' "$tgt" \
    "$(grep -c '\.vgpr_count:' "$W/n.txt")" "$(g vgpr_count)" "$(g sgpr_count)" \
    "$(g group_segment_fixed_size)" "$(s sgpr_spill_count)" "$(s vgpr_spill_count)"
done
