#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
B="${1:-../retail-blueprint}"
CACHE="${2:-../lab-assets}"
PY="$B/.venv/bin/python"
"$PY" fetch.py "$CACHE"
"$PY" hstu_probe.py "$CACHE/pt.py"
"$PY" run.py "$B" "$CACHE"
"$PY" adapt.py "$B" "$CACHE"
"$PY" run.py "$B" --missions
"$PY" verify.py
"$PY" render.py
