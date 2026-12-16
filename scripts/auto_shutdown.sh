#!/usr/bin/env bash
# In-machine watchdog: stop billing after N minutes even if the session is forgotten.
# On RunPod this complements the server-side stopAt set by `pdcluster-runpod create`.
#   scripts/auto_shutdown.sh 75        # arm
#   scripts/auto_shutdown.sh --cancel  # disarm
#   scripts/auto_shutdown.sh --check   # show which mechanism would be used
set -euo pipefail
PIDFILE=/tmp/pdcluster_auto_shutdown.pid
LOG=/tmp/pdcluster_auto_shutdown.log

mechanism() {
    if [[ -n "${RUNPOD_POD_ID:-}" && -n "${RUNPOD_API_KEY:-}" ]]; then
        echo runpod   # pod-scoped key injected by RunPod
    elif command -v shutdown >/dev/null && [[ ! -f /.dockerenv ]]; then
        echo poweroff # VM: launch AWS instances with shutdown behavior = terminate
    else
        echo none
    fi
}

fire() {
    case "$(mechanism)" in
        runpod)
            curl -sS -X POST "https://api.runpod.io/v2/pods/${RUNPOD_POD_ID}/action" \
                -H "Authorization: Bearer ${RUNPOD_API_KEY}" \
                -H "Content-Type: application/json" -d '{"action":"stop"}' ;;
        poweroff) shutdown -h now || sudo shutdown -h now ;;
        *) echo "no shutdown mechanism available" ;;
    esac
}

case "${1:-}" in
    --check) echo "mechanism: $(mechanism)"; exit 0 ;;
    --cancel)
        if [[ -f $PIDFILE ]] && kill "$(cat "$PIDFILE")" 2>/dev/null; then echo "disarmed"; fi
        rm -f "$PIDFILE"; exit 0 ;;
    --fire) sleep "$(( $2 * 60 ))"; echo "$(date -u +%T) firing"; fire; exit 0 ;;
    ''|*[!0-9]*) echo "usage: $0 MINUTES | --cancel | --check" >&2; exit 2 ;;
esac

[[ "$(mechanism)" == none ]] && { echo "WARNING: no shutdown mechanism; stop the machine manually" >&2; exit 1; }
[[ -f $PIDFILE ]] && kill "$(cat "$PIDFILE")" 2>/dev/null || true
nohup "$0" --fire "$1" >"$LOG" 2>&1 &
echo $! >"$PIDFILE"
echo "auto-shutdown armed: $(mechanism) in $1 min ($(date -u -d "+$1 min" +%T) UTC), log $LOG"
