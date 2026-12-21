#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$root/runtime/matplotlib"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLFM_PYTHON="${VLFM_PYTHON:-/home/carl/miniforge3/envs/vlfm/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# Dedicated ports and session; refuse collisions, never stop another process.
"$VLFM_PYTHON" - <<'PY'
import socket
for port in (12281,12282,12283,12284):
 with socket.socket() as s: s.bind(('127.0.0.1',port))
PY
session="bamos_vlfm_models"
if tmux has-session -t "$session" 2>/dev/null; then echo "Session already exists: $session" >&2; exit 1; fi
for pair in grounding_dino:12281 blip2itm:12282 sam:12283 yolov7:12284; do
 model="${pair%:*}"; port="${pair#*:}"
 command="cd '$root' && env PYTHONPATH='$PYTHONPATH' PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR='$MPLCONFIGDIR' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES='$CUDA_VISIBLE_DEVICES' '$VLFM_PYTHON' -um vlfm.vlm.$model --port $port > '$root/results/phase0_baseline/services/$model.log' 2>&1"
 if [[ "$model" == grounding_dino ]]; then tmux new-session -d -s "$session" -n "$model" "$command"; else tmux new-window -t "$session" -n "$model" "$command"; fi
done
echo "Started dedicated session $session; inspect results/phase0_baseline/services/*.log"
