#!/usr/bin/env bash
# Train the detector only while nobody needs the GPU.
#
#   scripts/r8_job.sh gpu_guard 256M scripts/r8_gpu_guard.sh
#   scripts/r8_job.sh gpu_guard 256M env CONFIG=configs/detection_r8_ft.yaml RUN=round8_ft scripts/r8_gpu_guard.sh
#
# This machine is also where the owner plays games, on an 8 GB card. A multi-hour run on
# top of a game hurts both: the game stutters and CUDA under WSL spills into system memory.
# So this waits for the card to be free, stops training when a game opens, and resumes
# when it closes. YOLO saves last.pt every epoch, so a stop costs at most one epoch.
#
# Stop everything:  systemctl stop r8-gpu_guard r8-train_detector
set -uo pipefail
cd "$(dirname "$0")/.."

GAMES='VALORANT|deadlock|Shipping|\.exe.*Game|cs2\.exe|dota2\.exe'
NEEDED_FREE_MB=5000
POLL_SECONDS=60
SMI=/mnt/c/Windows/System32/nvidia-smi.exe
LOG=runs/reports/r8_train_detector.log
CONFIG="${CONFIG:-configs/detection_r8.yaml}"
RUN="${RUN:-round8}"

# If the card cannot be read, say a game is running: stopping needlessly costs an epoch,
# training blind on top of a match is what this script exists to prevent.
game_running() {
    local listing
    listing="$("$SMI" 2>/dev/null)"
    [ -z "$listing" ] || grep -qE "$GAMES" <<<"$listing"
}
# Absolute path: a systemd service does not get /usr/lib/wsl/lib on its PATH.
free_mb() {
    local free
    free="$(/usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)"
    echo "${free:-0}"
}
training() { systemctl is-active --quiet r8-train_detector; }
last_pt() { find runs -path "*/${RUN}/weights/last.pt" 2>/dev/null | head -1; }
# Only what this guard's runs wrote counts: the log is shared with earlier runs.
START_LINE=$(( $( [ -f "$LOG" ] && wc -l <"$LOG" || echo 0 ) + 1 ))
finished() { [ -f "$LOG" ] && tail -n +"$START_LINE" "$LOG" | grep -qE 'epochs completed in|EarlyStopping: Training stopped'; }

failures=0
while true; do
    # A run the memory cap keeps killing will not fix itself: give up instead of looping.
    if [ "$(systemctl show r8-train_detector -p Result --value 2>/dev/null)" = "oom-kill" ]; then
        failures=$((failures + 1))
        systemctl reset-failed r8-train_detector 2>/dev/null
        if [ "$failures" -ge 3 ]; then
            echo "$(date '+%F %T') tres caidas por memoria seguidas: me detengo"
            exit 1
        fi
    fi
    if finished; then
        echo "$(date '+%F %T') entrenamiento terminado"
        exit 0
    fi
    if training; then
        if game_running; then
            echo "$(date '+%F %T') juego abierto: detengo el entrenamiento"
            systemctl stop r8-train_detector
        fi
    elif ! game_running && [ "$(free_mb)" -ge "$NEEDED_FREE_MB" ]; then
        resume="$(last_pt)"
        echo "$(date '+%F %T') GPU libre: ${resume:+retomo desde $resume}${resume:-arranco de cero}"
        if [ -n "$resume" ]; then
            scripts/r8_job.sh train_detector 10G .venv/bin/python -m facings.detection.train_yolo --config "$CONFIG" --resume "$resume"
        else
            scripts/r8_job.sh train_detector 10G .venv/bin/python -m facings.detection.train_yolo --config "$CONFIG"
        fi
    fi
    sleep "$POLL_SECONDS"
done
