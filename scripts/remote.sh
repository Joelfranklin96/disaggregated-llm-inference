#!/usr/bin/env bash
# Move the repo to a GPU host and results back, over plain SSH (no git remote or rsync needed).
#   scripts/remote.sh push "ssh root@1.2.3.4 -p 12345 -i ~/.ssh/runpod_ed25519"
#   scripts/remote.sh run  "ssh root@1.2.3.4 -p 12345" scripts/phase1_session.sh
#   scripts/remote.sh pull "ssh root@1.2.3.4 -p 12345"
# The first argument is the `ssh` command printed by `pdcluster-runpod create`.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE_DIR="${REMOTE_DIR:-/root/pdcluster}"
action="${1:?usage: $0 push|run|pull SSH_COMMAND [CMD...]}"
read -r -a ssh_cmd <<<"${2:?ssh command required}"
shift 2
ssh_cmd+=(-o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30)

case $action in
    push)
        # Datasets are not pushed: pdcluster-bench downloads them on the host.
        tar czf - -C "$ROOT" --exclude=./runs --exclude=./data --exclude=./.git \
            --exclude='*.egg-info' --exclude='__pycache__' --exclude='.*_cache' . \
            | "${ssh_cmd[@]}" "mkdir -p $REMOTE_DIR && tar xzf - -C $REMOTE_DIR"
        # No .git on the host; results record this revision instead.
        rev=$(git -C "$ROOT" describe --always --dirty 2>/dev/null || echo unknown)
        "${ssh_cmd[@]}" "echo $rev >$REMOTE_DIR/REVISION"
        echo "pushed $rev to $REMOTE_DIR" ;;
    run)
        # nohup: the command survives a dropped connection (re-attach with
        # `tail -f $REMOTE_DIR/runs/remote_run.log`). Login shell loads the pod env.
        "${ssh_cmd[@]}" bash -l -s <<EOF
cd $REMOTE_DIR && mkdir -p runs
nohup $(printf '%q ' "$@") >runs/remote_run.log 2>&1 </dev/null &
pid=\$!
tail --pid=\$pid -n +1 -f runs/remote_run.log
wait \$pid
EOF
        ;;
    pull)
        mkdir -p "$ROOT/runs"
        "${ssh_cmd[@]}" "cd $REMOTE_DIR && tar czf - runs" | tar xzf - -C "$ROOT"
        echo "pulled into $ROOT/runs" ;;
    *) echo "unknown action $action" >&2; exit 2 ;;
esac
