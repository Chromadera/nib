#!/usr/bin/env bash
# Staged paired A/B of the branch on the current base: one binary per launch-config stage,
# built by swapping the single HIP file the branch touches, then an interleaved `nib bench`
# ladder. Output feeds scripts/agg_bench_ab.py (the staged A/B tables in NOTES.md).
#
#   MODEL=<model.gguf> SCRATCH=<disk work dir> [PASSES=3] scripts/engine_staged.sh
#   BASE_BRANCH=<name>   ref the stages are diffed against (default: main)
#   FILES="a.hip b.hip"  the source files the branch changes (default: the one matrix file)
#   SKIP_BUILD=1         reuse the nib_b* binaries in SCRATCH instead of rebuilding
#
# One stage per commit that touches any of FILES, oldest first, and the whole FILES set is
# swapped together, so a branch that tunes two HIP kernels gets one binary per lever rather
# than one per file. Keep every lever its own stage: a launch-config change and a scheduling
# change measured in the same binary cannot be attributed.
#
# BASE_BRANCH must be a real ref, not "the branch base": in a rebase the parent branch is
# usually already merged into main, so the comparison base moves. Print it in the log (it
# does not appear in the engine banner), because the numbers are only interpretable against
# that base. Once the parent is merged, main IS the base and any stage main already absorbed
# measures ~0 - that is a result, not a fault in the harness.
#
# Read each stage per --ubatch and per quant before believing it. A tier keyed on M
# (256 < M <= 512) only runs when the micro-batch is that small, so at --ubatch 1024 with a
# deep prompt such a stage is inert by construction; on an IQ/GSQ-RCO MoE checkpoint the
# NVFP4 MoE tiers never run at all. Run the ladder at both ubatch settings and on every
# quant the box can load, and save one log per quant.
#
# Each stage is measured interleaved with every other stage inside each pass, so thermal and
# clock drift hit all stages of a pass equally. The stages are the commits that touch the
# kernel file, oldest first.
set -u
R=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
MODEL=${MODEL:?set MODEL to the gguf path}
SCRATCH=${SCRATCH:?set SCRATCH to a disk-backed work dir (not under /tmp on a tmpfs host)}
PASSES=${PASSES:-2}
PP_PROMPTS=${PP_PROMPTS:-"512 1024 4096 8192"}
# --ubatch settings to walk. Keep the default (the production band) but allow the small-M
# band: tiers keyed on M <= 256 and the TM=32 MoE tiers only run there.
UBATCHES=${UBATCHES:-"512 1024"}
# Subset of stage indices to measure (the array keeps its numbering, so nib_b* names stay
# stable). Default: every stage.
RUN_STAGES=${RUN_STAGES:-}
PP_REPEAT=${PP_REPEAT:-2}
TG_N=${TG_N:-8}
FILES=${FILES:-src/kernels_wmma_prefill.hip}
read -ra FLIST <<< "$FILES"
COMMON="-c 262848 --kv-type q4_1 --sparse-pages 224"
export HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0
# Scratch goes on disk, not in /tmp: on a box where /tmp is tmpfs, scratch competes with page
# cache for system RAM, and a run started while memory is tight can be pushed into swap and
# measure a regression that is not there.
export TMPDIR=${TMPDIR:-$SCRATCH/tmp}
MIN_AVAIL_GIB=${MIN_AVAIL_GIB:-12}
mkdir -p "$SCRATCH" "$TMPDIR"

OUT=$SCRATCH/engine_staged.txt

wait_for_ram() {
  while :; do
    avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
    [ "${avail:-0}" -ge "$MIN_AVAIL_GIB" ] && return 0
    echo "--- RAM GUARD: ${avail} GiB available < ${MIN_AVAIL_GIB} GiB, waiting" >> "$OUT"
    sleep 60
  done
}

# Stage revisions, base first: each stage is the state of every file in FILES at that commit.
# Commit counting (HEAD~N) is deliberately avoided because it breaks as soon as the branch
# grows.
BASE_BRANCH=${BASE_BRANCH:-main}
BASE=$(git -C "$R" merge-base HEAD "$BASE_BRANCH")
CHANGER=$(git -C "$R" rev-list --reverse --no-merges "$BASE"..HEAD -- "${FLIST[@]}")
LAST=$(git -C "$R" rev-list -n1 "$BASE"..HEAD -- "${FLIST[@]}")
STAGES=("$BASE")                              # b0 = branch base
for rev in $CHANGER; do STAGES+=("$rev"); done
# HEAD only if it carries a different copy of FILES than the newest commit that touched them
same=1
for f in "${FLIST[@]}"; do
    [ "$(git -C "$R" rev-parse "HEAD:$f")" = "$(git -C "$R" rev-parse "$LAST:$f")" ] || same=0
done
[ "$same" = 1 ] || STAGES+=("HEAD")

# restore(rev): write the rev's copy of every file in FILES into the working tree
restore() {
    local rev=$1 f
    for f in "${FLIST[@]}"; do git show "$rev:$f" > "$f" || return 1; done
}

cd "$R" || exit 1
# SKIP_BUILD=1 re-runs the ladder against nib_b* already present in $SCRATCH - use it to
# measure a second quant with exactly the same binaries, so the only variable is the model.
if [ "${SKIP_BUILD:-0}" != 1 ]; then
  for i in "${!STAGES[@]}"; do
    # `git show <rev>:<path>` rather than `git checkout <rev>:<path> -- <path>`: the latter
    # resolves to a blob, which this git refuses to read as a tree.
    restore "${STAGES[$i]}" || exit 1
    cmake --build build -j6 > "$SCRATCH/build_b$i.log" 2>&1 || { echo "build b$i failed"; exit 1; }
    cp build/nib "$SCRATCH/nib_b$i"
    md5sum "$SCRATCH/nib_b$i" | cut -c1-12 | tr -d '\n'; echo "  b$i  ${STAGES[$i]}"
  done
  git checkout HEAD -- "${FLIST[@]}"
else
  for i in "${!STAGES[@]}"; do
    if [ -n "$RUN_STAGES" ]; then
      case " $RUN_STAGES " in *" b$i "*) ;; *) continue ;; esac
    fi
    [ -x "$SCRATCH/nib_b$i" ] || { echo "SKIP_BUILD set but $SCRATCH/nib_b$i is missing"; exit 1; }
    md5sum "$SCRATCH/nib_b$i" | cut -c1-12 | tr -d '\n'; echo "  b$i  ${STAGES[$i]} (reused)"
  done
fi
if [ -n "$RUN_STAGES" ]; then
  echo "=== measured stages ==="; echo "  $RUN_STAGES"
fi

echo "=== device ==="; "$SCRATCH/nib_b0" --version
echo "=== model ==="; echo "$MODEL"
echo "=== base ref ==="; echo "$BASE_BRANCH ($(git rev-parse --short "$BASE_BRANCH"))"
echo "=== branch ==="; git rev-parse --abbrev-ref HEAD
echo "=== stage binaries ==="
for i in "${!STAGES[@]}"; do echo "  b$i = $(git rev-parse --short "${STAGES[$i]}")  $(git log -1 --format=%s "${STAGES[$i]}")"; done
echo "  files swapped per stage: $FILES"
echo

for p in $(seq 1 "$PASSES"); do
  for U in $UBATCHES; do
    for P in $PP_PROMPTS; do
      for b in "${!STAGES[@]}"; do
        if [ -n "$RUN_STAGES" ]; then
          case " $RUN_STAGES " in *" b$b "*) ;; *) continue ;; esac
        fi
        wait_for_ram
        echo "--- pass${p} ubatch${U} pp${P} b${b} $(date -Is)" >> "$OUT"
        "$SCRATCH/nib_b$b" bench -m "$MODEL" $COMMON --ubatch "$U" \
            -p "$P" -n "$TG_N" -r "$PP_REPEAT" -d 0 >> "$OUT" 2>&1
      done
    done
  done
done
