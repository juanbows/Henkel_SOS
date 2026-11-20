#!/usr/bin/env bash
# Run a heavy job so that neither it nor the editor can take the other one down.
#
#   scripts/r8_job.sh <name> <memory-limit> <command...>
#   scripts/r8_job.sh train_v2 8G .venv/bin/python -m facings.recognition.train_brand_classifier --config c.yaml
#
# Why this exists. On 2026-11-06 an inference batch reached 7 GB next to a training run,
# the kernel started killing processes, and closing VS Code then shut WSL down with the
# job still inside it. So:
#   - it runs as a systemd service, not a child of the terminal or the editor;
#   - a memory cap means that if it grows, the kernel kills this job, not the editor;
#   - a hidden wsl.exe keeps the VM up when the last window closes.
#
# Follow it with:  tail -f runs/reports/r8_<name>.log
# Is it alive?     systemctl is-active r8-<name>
# Stop it:         systemctl stop r8-<name>
# Stop keepalive:  pkill -f '^/bin/sleep 987654321'
set -euo pipefail

NAME="${1:?uso: scripts/r8_job.sh <nombre> <limite-memoria> <comando...>}"
MEMORY="${2:?falta el limite de memoria, p. ej. 8G}"
shift 2
[ "$#" -gt 0 ] || { echo "falta el comando" >&2; exit 2; }

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOG="$ROOT/runs/reports/r8_${NAME}.log"
mkdir -p "$(dirname "$LOG")"

if systemctl is-active --quiet "r8-${NAME}"; then
    echo "r8-${NAME} ya esta corriendo" >&2
    exit 1
fi
systemctl reset-failed "r8-${NAME}" 2>/dev/null || true

# PowerShell joins these arguments with spaces and no quoting, so the command has to be
# a single word and is recognised by this unusual sleep length.
KEEPALIVE="/bin/sleep 987654321"
if ! pgrep -f "^${KEEPALIVE}" >/dev/null; then
    /mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe -NoProfile -Command \
        "Start-Process -WindowStyle Hidden -FilePath wsl.exe -ArgumentList '-d','${WSL_DISTRO_NAME:-Ubuntu}','--exec','${KEEPALIVE}'" \
        >/dev/null 2>&1 || echo "AVISO: no se pudo lanzar el keepalive de WSL" >&2
fi

echo "=== $(date '+%F %T') $*" >> "$LOG"
systemd-run --quiet --collect --unit="r8-${NAME}" --working-directory="$ROOT" \
    -p MemoryMax="$MEMORY" -p MemorySwapMax=1G -p OOMPolicy=stop -p Nice=5 \
    --setenv=HOME="$HOME" --setenv=PYTHONPATH=src --setenv=PYTHONUNBUFFERED=1 \
    /bin/bash -c 'log="$1"; shift; exec "$@" >> "$log" 2>&1' r8-job "$LOG" "$@"

echo "r8-${NAME} lanzado (limite $MEMORY), log en runs/reports/r8_${NAME}.log"
