#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export BAMOS_CONFIG="${BAMOS_CONFIG:-$root/config/bamos/active.json}"
export BAMOS_MODE=active
export BAMOS_OUTPUT="${BAMOS_OUTPUT:-$root/results/phase2_active/run_$(date +%Y%m%d_%H%M%S)}"
exec "$root/scripts/run_baseline.sh" "$@"
