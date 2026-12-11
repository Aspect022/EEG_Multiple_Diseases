#!/usr/bin/env bash
# =============================================================================
#  QSpikeXAI / EEG_new — START EVERYTHING
#
#      bash start.sh
#
#  1. pulls the latest code (fast-forward only, never overwrites local edits)
#  2. decrypts .env.enc -> .env (W&B key), using the first of:
#        $QSX_ENV_PASS   |   ~/.qsx_env_pass   |   one hidden prompt
#  3. launches run_everything.sh under nohup + setsid (SIGHUP ignored), so the
#     whole pipeline keeps running after you close the terminal / SSH session
#
#  Zero-interaction from then on:   bash start.sh --save-pass   (asks once,
#  stores the passphrase in ~/.qsx_env_pass with chmod 600; later runs ask nothing)
#
#  Any run_everything.sh option is passed through, e.g.
#      bash start.sh --quick
#      bash start.sh --tasks depression,parkinsons --seeds 5
#
#  Follow:  tail -f logs/run_everything.log
#  Stop:    bash start.sh --stop
# =============================================================================
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p logs

case "${1:-}" in
    --stop)
        if [[ -f logs/run_everything.pid ]]; then
            kill -- "-$(cat logs/run_everything.pid)" 2>/dev/null || kill "$(cat logs/run_everything.pid)" 2>/dev/null
        fi
        pkill -f "qspikexai\.(train|run_all|data\.)" 2>/dev/null
        echo "stopped (re-run 'bash start.sh' to resume where it left off)"
        exit 0 ;;
    --status)
        echo "finished runs: $(grep -c '"done"' outputs/qspikexai/status.json 2>/dev/null || echo 0)"
        echo "failed runs:   $(grep -c '"failed"' outputs/qspikexai/status.json 2>/dev/null || echo 0)"
        tail -n 5 logs/run_everything.log 2>/dev/null
        exit 0 ;;
    --save-pass)
        shift
        read -r -s -p "Passphrase for .env.enc (stored in ~/.qsx_env_pass, chmod 600): " P; echo
        umask 077; printf '%s\n' "$P" > "$HOME/.qsx_env_pass"; unset P
        echo "saved." ;;
esac

if pgrep -f "qspikexai\.(run_all|train)" >/dev/null 2>&1; then
    echo "A QSpikeXAI run is already active. Use 'bash start.sh --status' or '--stop' first."
    exit 1
fi

if [[ -d .git ]] && command -v git >/dev/null; then
    git pull --ff-only -q 2>/dev/null && echo "code up to date ($(git log -1 --format=%h))" \
        || echo "git pull skipped (offline or local changes) - using current checkout"
fi

# refresh .env from the committed encrypted copy when that copy is newer
if [[ -f .env && -f .env.enc && .env.enc -nt .env ]]; then
    mv .env .env.old
fi

exec bash run_everything.sh "$@"
