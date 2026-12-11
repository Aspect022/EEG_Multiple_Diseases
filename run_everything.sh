#!/usr/bin/env bash
# =============================================================================
#  QSpikeXAI-Net — ONE COMMAND, end to end
#
#      bash run_everything.sh
#
#  It immediately detaches itself (nohup + setsid, SIGHUP ignored), so closing
#  the SSH session / terminal does NOT stop it.  Then, unattended:
#    1. creates .venv and installs requirements-qspikexai.txt (CUDA torch)
#    2. configures Weights & Biases from WANDB_API_KEY or .env (offline if none)
#    3. downloads every dataset (checksummed, resumable)
#    4. preprocesses them into cache/
#    5. runs the CPU test-suite (aborts before wasting GPU time if broken)
#    6. trains the full matrix on all GPUs:
#         5 tasks x 12 models x 5 subject-level folds x 3 seeds
#    7. writes summary tables + significance tests (results/qspikexai_summary.md)
#    8. runs the XAI report for the proposed model (results/xai/)
#  Everything is resumable: just run the same command again after any crash.
#
#  Options (all optional):
#    --quick              tiny smoke run (3 epochs, 20 steps/epoch, 1 seed)
#    --tasks a,b          subset of: sleep_apnea,sleep_apnea_eeg,schizophrenia,depression,dementia
#    --models a,b         subset of models (see qspikexai/config.py)
#    --seeds N  --folds N  --epochs N  --jobs-per-gpu N  --batch-size N
#    --foreground         do not detach (for debugging)
#
#  Watch:   tail -f logs/run_everything.log
#  Status:  cat outputs/qspikexai/status.json | grep -c '"done"'
#  Stop:    kill $(cat logs/run_everything.pid)   (then pkill -f qspikexai.train)
# =============================================================================
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO"
mkdir -p logs
LOG="$REPO/logs/run_everything.log"

FOREGROUND=0
for a in "$@"; do [[ "$a" == "--foreground" ]] && FOREGROUND=1; done

# ---------------------------------------------------- decrypt W&B key (.env.enc)
# .env.enc = openssl AES-256-CBC, PBKDF2-SHA256 600k iterations, base64 (same scheme as
# CardioEquation).  Passphrase, first found of:
#   $QSX_ENV_PASS  |  ~/.qsx_env_pass (chmod 600, one line)  |  asked once here BEFORE detaching
if [[ ! -f .env && -f .env.enc ]]; then
    PASS="${QSX_ENV_PASS:-}"
    if [[ -z "$PASS" && -f "$HOME/.qsx_env_pass" ]]; then
        PASS="$(head -n1 "$HOME/.qsx_env_pass" | tr -d '\r\n')"
    fi
    if [[ -z "$PASS" && -t 0 ]]; then
        read -r -s -p "Passphrase for .env.enc (Enter = run without W&B): " PASS; echo
    fi
    if [[ -n "$PASS" ]]; then
        if printf '%s' "$PASS" | openssl enc -d -aes-256-cbc -pbkdf2 -iter 600000 -md sha256 -a -A \
               -in .env.enc -out .env.tmp -pass stdin 2>/dev/null && grep -q '^WANDB_API_KEY=.\+' .env.tmp; then
            mv .env.tmp .env && chmod 600 .env && echo "W&B key decrypted to .env"
        else
            rm -f .env.tmp; echo "Wrong passphrase - continuing with W&B offline."
        fi
    fi
    unset PASS QSX_ENV_PASS
fi

# ---------------------------------------------------------------- detach
if [[ "${QSX_DETACHED:-0}" != "1" && "$FOREGROUND" == "0" ]]; then
    export QSX_DETACHED=1
    echo "" >> "$LOG"
    echo "================ NEW RUN $(date '+%F %T') ================" >> "$LOG"
    nohup setsid bash "$0" "$@" >> "$LOG" 2>&1 < /dev/null &
    PID=$!
    echo "$PID" > logs/run_everything.pid
    echo "QSpikeXAI pipeline started in the background (PID $PID)."
    echo "It keeps running after you log out."
    echo "  Follow:  tail -f $LOG"
    exit 0
fi
trap '' HUP

# ---------------------------------------------------------------- args
QUICK=0; RUN_ARGS=(); TASKS="all"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --quick)      QUICK=1; shift ;;
        --foreground) shift ;;
        --tasks)      TASKS="$2"; shift 2 ;;
        --models|--seeds|--folds|--epochs|--jobs-per-gpu|--batch-size|--patience|--num-workers)
                      RUN_ARGS+=("$1" "$2"); shift 2 ;;
        *)            echo "unknown option $1"; exit 2 ;;
    esac
done
if [[ "$QUICK" == "1" ]]; then
    RUN_ARGS+=(--epochs 3 --seeds 1 --max-steps-per-epoch 20)
    export QSX_OUTPUT_ROOT="$REPO/outputs/qspikexai_quick"
    export QSX_RESULTS_ROOT="$REPO/results/quick"
fi

step() { echo; echo "======== [$(date '+%F %T')] $* ========"; }
die()  { echo "FATAL: $*"; exit 1; }

# ---------------------------------------------------------------- 1. python env
step "1/8 Python environment"
PY=""
for c in python3.12 python3.11 python3.10 python3; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)'; then
        PY="$c"; break
    fi
done
[[ -n "$PY" ]] || die "Python >= 3.9 not found"
if [[ ! -x .venv/bin/python ]]; then
    "$PY" -m venv .venv || die "venv creation failed (apt install python3-venv?)"
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip wheel -q
python -m pip install -r requirements-qspikexai.txt -q || die "pip install failed"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total --format=csv
    if ! python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
        echo "torch cannot see the GPU - installing the CUDA 12.8 wheel"
        python -m pip install --force-reinstall -q torch --index-url https://download.pytorch.org/whl/cu128 \
            || python -m pip install --force-reinstall -q torch --index-url https://download.pytorch.org/whl/cu126
    fi
fi
python - <<'EOF'
import torch, sys
print(f"python {sys.version.split()[0]} | torch {torch.__version__} | cuda {torch.cuda.is_available()} "
      f"| gpus {torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    print("  ", i, torch.cuda.get_device_name(i))
EOF

# ---------------------------------------------------------------- 2. W&B
step "2/8 Weights & Biases"
if [[ -f .env ]]; then
    set -a; # shellcheck disable=SC1091
    source .env; set +a
    echo "loaded .env"
fi
export WANDB_PROJECT="${QSX_WANDB_PROJECT:-EEG_new}"      # overrides any value in .env
export WANDB_SILENT=true
if [[ -n "${WANDB_API_KEY:-}" ]]; then
    if python -c "import os,wandb,sys; sys.exit(0 if wandb.login(key=os.environ['WANDB_API_KEY'], relogin=True, verify=True) else 1)" >/dev/null 2>&1; then
        export WANDB_MODE=online
        echo "W&B online -> project '$WANDB_PROJECT'"
    else
        export WANDB_MODE=offline
        echo "W&B key rejected or no internet -> offline mode (sync later: wandb sync <run dir>)"
    fi
elif [[ -f "$HOME/.netrc" ]] && grep -q "api.wandb.ai" "$HOME/.netrc"; then
    export WANDB_MODE=online
    echo "W&B online via ~/.netrc"
else
    export WANDB_MODE=offline
    echo "No WANDB_API_KEY (.env or environment) -> W&B offline; runs are still saved locally."
fi

# ---------------------------------------------------------------- 3. data
# Small datasets are fetched first so training starts within the hour; the two
# large ones (CinC 2018 ~130 GB raw, CHB-MIT ~43 GB raw) are streamed in the
# background (qspikexai/data/stream.py picks keep / stream / partial mode from
# free disk), and their runs are scheduled once they are ready.
SPLIT=$(python - "$TASKS" "$QUICK" <<'EOF'
import sys
from qspikexai.config import TASKS
sel, quick = sys.argv[1], sys.argv[2] == "1"
ts = list(TASKS) if sel == "all" else [t.strip() for t in sel.split(",") if t.strip()]
bad = [t for t in ts if t not in TASKS]
if bad:
    sys.exit(f"unknown task(s): {bad}")
small = [t for t in ts if not TASKS[t].extra.get("big")]
big = [t for t in ts if TASKS[t].extra.get("big") and not (quick and sel == "all")]
print(",".join(small) + " " + ",".join(big))
EOF
) || die "bad --tasks"
SMALL_TASKS="${SPLIT%% *}"; BIG_TASKS="${SPLIT#* }"
echo "small datasets: ${SMALL_TASKS:-none}"
echo "large datasets: ${BIG_TASKS:-none} (background)"
WORKERS=$(( $(nproc) > 32 ? 32 : $(nproc) ))

BIG_PID=""
if [[ -n "$BIG_TASKS" ]]; then
    # disk-aware: keeps raw files if they fit, otherwise download -> preprocess -> delete in batches
    python -m qspikexai.data.stream --tasks "$BIG_TASKS" --workers "$WORKERS" \
        > logs/large_datasets.log 2>&1 &
    BIG_PID=$!
    echo "large-dataset download running (PID $BIG_PID) -> logs/large_datasets.log"
fi

if [[ -n "$SMALL_TASKS" ]]; then
    step "3/8 Downloading datasets"
    python -m qspikexai.data.download --tasks "$SMALL_TASKS" || echo "download step reported errors (continuing)"
    step "4/8 Preprocessing"
    python -m qspikexai.data.prepare --tasks "$SMALL_TASKS" --workers "$WORKERS" \
        || echo "prepare step reported errors (continuing)"
fi

# ---------------------------------------------------------------- 5. tests
step "5/8 Test-suite (CPU)"
CUDA_VISIBLE_DEVICES="" WANDB_MODE=disabled python -m pytest -q -p no:cacheprovider tests/test_qspikexai.py \
    || die "tests failed - not starting GPU training. See output above."

# ---------------------------------------------------------------- 6. train
step "6/8 Training the experiment matrix"
if [[ -n "$SMALL_TASKS" ]]; then
    python -m qspikexai.run_all --tasks "$SMALL_TASKS" ${RUN_ARGS[@]+"${RUN_ARGS[@]}"} --skip-summary \
        || echo "run_all exited with errors"
fi
if [[ -n "$BIG_PID" ]]; then
    step "6b/8 Waiting for the large datasets"
    wait "$BIG_PID"; tail -n 20 logs/large_datasets.log
    python -m qspikexai.run_all --tasks "$BIG_TASKS" ${RUN_ARGS[@]+"${RUN_ARGS[@]}"} --skip-summary \
        || echo "run_all exited with errors"
fi
cat data/DOWNLOAD_STATUS.json 2>/dev/null || true

# ---------------------------------------------------------------- 7. summary
step "7/8 Summary tables"
python -m qspikexai.summarize || echo "summary failed"

# ---------------------------------------------------------------- 8. XAI
step "8/8 Explainability report"
python -m qspikexai.xai_report --tasks "$TASKS" || echo "xai report failed"

step "ALL DONE"
echo "Tables:  ${QSX_RESULTS_ROOT:-results}/qspikexai_summary.md"
echo "XAI:     ${QSX_RESULTS_ROOT:-results}/xai/"
echo "Runs:    ${QSX_OUTPUT_ROOT:-outputs/qspikexai}/runs/"
