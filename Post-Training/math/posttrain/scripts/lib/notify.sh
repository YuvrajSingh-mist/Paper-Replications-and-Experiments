#!/usr/bin/env bash
# User-visible alerts (do not depend on Cursor agent wakes).
# Usage: bash scripts/lib/notify.sh <title> <message>
#    or: source scripts/lib/notify.sh && notify.sh <title> <message>
notify.sh() {
  local TITLE="${1:-posttrain}"
  local MSG="${2:-done}"
  MSG="${MSG//$'\n'/ }"
  MSG="${MSG:0:200}"

  if command -v osascript >/dev/null 2>&1; then
    /usr/bin/osascript \
      -e "display notification \"${MSG//\"/\\\"}\" with title \"${TITLE//\"/\\\"}\" sound name \"Glass\"" \
      >/dev/null 2>&1 || true
  fi

  local HERE ROOT LOG
  HERE="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
  ROOT="$(cd "$HERE/../.." && pwd)"
  LOG="${POSTTRAIN_NOTIFY_LOG:-$ROOT/outputs/notify.log}"
  mkdir -p "$(dirname "$LOG")"
  printf '%s\t%s\t%s\n' "$(date '+%Y-%m-%dT%H:%M:%S%z')" "$TITLE" "$MSG" >>"$LOG"
}

# Allow: bash scripts/lib/notify.sh "title" "msg"
if [[ "${BASH_SOURCE[0]:-}" == "$0" ]]; then
  notify.sh "$@"
fi
