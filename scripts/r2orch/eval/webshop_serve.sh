#!/usr/bin/env bash
# Start the WebShop environment service built by webshop_setup.sh (see webshop_env.py for its interface).
#
#   scripts/r2orch/eval/webshop_serve.sh runs/eval/webshop/episodes.jsonl
#
# The argument is the episode log of this evaluation run; it must not exist yet (one log holds one run).
# Variables: R2ORCH_DATA_ROOT; JAVA_HOME (Java 11) unless java is on PATH; WEBSHOP_PORT (18020);
# WEBSHOP_MAX_ACTIONS (16, the action limit of one task); WEBSHOP_SEED (0); WEBSHOP_PRODUCTS (all).
# Score the episode log afterwards with scripts/r2orch/eval/webshop_score.py.
set -euo pipefail

if [[ $# -ne 1 || "$1" == "-h" || "$1" == "--help" ]]; then
  sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed -e '$d' -e 's/^# \{0,1\}//'
  [[ $# -eq 1 ]] && exit 0
  exit 2
fi

: "${R2ORCH_DATA_ROOT:?set R2ORCH_DATA_ROOT}"
# The WebShop interpreter must not see packages or libraries of another Python (for example the training
# environment's): a library directory inside another site-packages is searched before this environment's own.
unset PYTHONPATH PYTHONHOME
if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
  LD_LIBRARY_PATH="$(tr ':' '\n' <<<"$LD_LIBRARY_PATH" | grep -v -E '/(site|dist)-packages/' | paste -sd: - || true)"
  export LD_LIBRARY_PATH
fi
SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

exec "$R2ORCH_DATA_ROOT/envs/webshop/bin/python" "$SCRIPTS/webshop_env.py" \
  --webshop "$R2ORCH_DATA_ROOT/webshop/WebShop" \
  --out "$1" \
  --port "${WEBSHOP_PORT:-18020}" \
  --max-actions "${WEBSHOP_MAX_ACTIONS:-16}" \
  --seed "${WEBSHOP_SEED:-0}" \
  --products "${WEBSHOP_PRODUCTS:-all}"
