#!/usr/bin/env bash
# Scrub deployment/host-identifying strings out of measurement logs before they are
# committed, then fail loudly if anything on the deny-list survives.
#
# Measurement numbers are never touched: this rewrites *where* a run happened, not *what* it
# measured. Run it on every log before it lands in raw/, and run --check before pushing.
#
#   scripts/scrub.sh <file…>          rewrite in place, then gate
#   scripts/scrub.sh --check <file…>  gate only
#
# The committed rules below are the host-independent ones (absolute home/mount paths, scratch
# dir naming, device serials/UUIDs/MACs). Host-specific values - machine name, service names,
# the deployment root, this session's scratch leaf - stay in a local untracked file so this
# script never carries them:
#
#   SCRUB_LOCAL=${SCRUB_LOCAL:-$HOME/.nib-scrub.local}
#     sub: s#<pattern>#<replacement>#g     rewrite one
#     deny: <regex>                        gate one
#
# `--check` uses the local file when present, so the gate proves the committed logs are clean
# of the host's own strings without those strings being in the repository.
set -u
CHECK=0
if [ "${1:-}" = "--check" ]; then CHECK=1; shift; fi
if [ $# -eq 0 ]; then echo "usage: scrub.sh [--check] <file…>"; exit 2; fi

SUBS=(
  's#^/home/[A-Za-z0-9._-]*#<home>#g'
  's#/home/[A-Za-z0-9._-]*#<home>#g'
  's#^/mnt/[A-Za-z0-9._-]*#<mount>#g'
  's#/mnt/[A-Za-z0-9._-]*#<mount>#g'
  # per-session scratch dirs follow nib-<topic>-<yyyy>-<mm>-<dd>; keep the shape, drop the leaf.
  's#\bnib-[a-z][a-z-]*-[0-9]{4}-[0-9]{2}-[0-9]{2}\b#<scratch>#g'
  's#\b/tmp/nib-[a-z-]+\b#<scratch>#g'
  's#\b[A-Za-z0-9._-]*\.local\b#<host>#g'
)
DENY='^/home/|/home/[A-Za-z0-9._-]|/mnt/[A-Za-z0-9._-]|\bnib-[a-z][a-z-]*-[0-9]{4}-[0-9]{2}-[0-9]{2}\b|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}|([0-9a-f]{2}:){5}[0-9a-f]{2}|GPU-[0-9a-f]{8}'

LOCAL=${SCRUB_LOCAL:-$HOME/.nib-scrub.local}
if [ -f "$LOCAL" ]; then
  while IFS= read -r line; do
    case "$line" in
      sub:*)  SUBS+=("${line#sub:}") ;;
      deny:*) DENY="$DENY|${line#deny:}" ;;
      ''|'#'*) ;;
    esac
  done < "$LOCAL"
  echo "scrub: host-local rules from $LOCAL ($(grep -c '^sub:' "$LOCAL" 2>/dev/null || echo 0) subs)"
else
  echo "scrub: WARNING no host-local rule file at $LOCAL; host-specific strings will not be caught"
fi

if [ "$CHECK" = 0 ]; then
  for f in "$@"; do
    [ "$(basename "$f")" = scrub.sh ] && continue   # never rewrite its own patterns
    for s in "${SUBS[@]}"; do sed -i "$s" "$f"; done
  done
fi

bad=0
for f in "$@"; do
  # a local rule file is not evidence, and this script contains the patterns as text
  [ "$(basename "$f")" = scrub.sh ] && continue
  hits=$(grep -nE "$DENY" "$f" || true)
  if [ -n "$hits" ]; then
    echo "DENY-LIST HIT in $f:"
    echo "$hits" | head -5
    bad=1
  fi
done
if [ "$bad" = 0 ]; then
  echo "SCRUB CLEAN: $#: file(s), no personal host/path/device strings"
fi
exit $bad
