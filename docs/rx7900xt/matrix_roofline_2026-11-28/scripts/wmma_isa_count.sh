#!/usr/bin/env bash
# Instruction-class check: what matrix opcodes does the device code of a built nib actually
# contain? Answers "is anything running MFMA instead of WMMA on RDNA3" from the shipped binary
# instead of from the source (the source can be clean while a header pulls in something else).
#
#   scripts/wmma_isa_count.sh <nib binary> [<nib binary> …]
#
# The fatbin holds one ELF per device translation unit; each is disassembled separately.
set -uo pipefail
OBJDUMP=${OBJDUMP:-/opt/rocm/llvm/bin/llvm-objdump}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
for bin in "$@"; do
  objcopy --dump-section .hip_fatbin="$WORK/fat.bin" "$bin" || { echo "no .hip_fatbin in $bin"; continue; }
  python3 - "$WORK/fat.bin" "$WORK" <<'PY'
import pathlib, re, sys
b = pathlib.Path(sys.argv[1]).read_bytes()
offs = [m.start() for m in re.finditer(b"\x7fELF\x02\x01", b)] + [len(b)]
out = pathlib.Path(sys.argv[2])
for i in range(len(offs) - 1):
    (out / f"tu{i}.elf").write_bytes(b[offs[i]:offs[i + 1]])
print(f"device translation units in the fatbin: {len(offs) - 1}")
PY
  echo -n "matrix opcodes: "
  cat "$WORK"/tu*.elf > "$WORK/all.txt" 2>/dev/null
  "$OBJDUMP" -d "$WORK"/tu*.elf 2>/dev/null | grep -oE 'v_(wmma|mfma)_[a-z0-9_]+' | sort | uniq -c | sort -rn | tr '\n' ';' | sed 's/;/ /g'
  echo
  echo "targets: $(for f in "$WORK"/tu*.elf; do "$OBJDUMP" -d "$f" 2>/dev/null | grep -m1 -oE 'amdgpu-amd-amdhsa-unknown-gfx[0-9]+' | grep -oE 'gfx[0-9]+'; done | sort | uniq -c | tr '\n' ' ')"
  rm -f "$WORK"/tu*.elf
done
