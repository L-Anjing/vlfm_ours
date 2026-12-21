#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$root/runtime/matplotlib"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLFM_PYTHON="${VLFM_PYTHON:-/home/carl/miniforge3/envs/vlfm/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
logdir="$root/results/bayesian_object_map/services/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$logdir"
# Dedicated ports and session; refuse collisions, never stop another process.
"$VLFM_PYTHON" - <<'PY'
import socket
for port in (12381,12382,12383,12384):
 with socket.socket() as s: s.bind(('127.0.0.1',port))
PY
session="object_bayes_models"
if tmux has-session -t "$session" 2>/dev/null; then echo "Session already exists: $session" >&2; exit 1; fi
pairs=(grounding_dino:12381 blip2itm:12382 sam:12383 yolov7:12384)
if [[ "${OBJECT_HM3D_SPLIT:-0}" == 1 ]]; then
  # All six HM3D policy names are COCO classes. Never use this profile for MP3D.
  pairs=(blip2itm:12382 sam:12383 yolov7:12384)
fi
for pair in "${pairs[@]}"; do
 model="${pair%:*}"; port="${pair#*:}"
 device=$CUDA_VISIBLE_DEVICES
 if [[ "${OBJECT_HM3D_SPLIT:-0}" == 1 ]]; then
   device=0
   if [[ "$model" == blip2itm ]]; then device=1; fi
 fi
 command="cd '$root' && env PYTHONPATH='$PYTHONPATH' PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR='$MPLCONFIGDIR' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES='$device' '$VLFM_PYTHON' -um vlfm.vlm.$model --port $port > '$logdir/$model.log' 2>&1"
 if [[ "$pair" == "${pairs[0]}" ]]; then tmux new-session -d -s "$session" -n "$model" "$command"; else tmux new-window -t "$session" -n "$model" "$command"; fi
done
echo "Started dedicated session $session; inspect $logdir/*.log"
