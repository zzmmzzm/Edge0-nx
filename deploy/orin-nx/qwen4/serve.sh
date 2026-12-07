#!/usr/bin/env bash
set -euo pipefail

state=${EDGE0_QWEN4_NX_HOME:-"$HOME/.local/share/edge0-nx-qwen4"}
port=${EDGE0_QWEN4_NX_PORT:-18096}
assets=$state/assets-compact
[[ -s "$assets/.verified" && -s "$assets/vision/mmproj-BF16.gguf" ]] || {
    echo "Run pack.sh to prepare the verified Qwen4 deployment." >&2
    exit 1
}
export PYTHONPATH="$state/terminal${PYTHONPATH:+:$PYTHONPATH}"
exec "$state/launcher/build/cpu/bin/edge0-infer" serve --model "$assets" \
    --alias edge0-35b-qwen4 --device cuda:0 --context 2048 \
    --host 127.0.0.1 --port "$port" --strata-dir "$state" \
    --strata-python "$state/.venv/bin/python" --model-option ple-io=direct "$@"
