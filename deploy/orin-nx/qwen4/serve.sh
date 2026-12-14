#!/usr/bin/env bash
set -euo pipefail

state=${EDGE0_QWEN4_NX_HOME:-"$HOME/.local/share/edge0-nx-qwen4"}
port=${EDGE0_QWEN4_NX_PORT:-18096}
assets=$state/assets-compact
[[ -s "$assets/.verified" && -s "$assets/vision/mmproj-BF16.gguf" ]] || {
    echo "Run pack.sh to prepare the verified Qwen4 deployment." >&2
    exit 1
}
runtime=$state
case ${EDGE0_QWEN4_NX_PREFILL:-legacy} in
    legacy) ;;
    staged-fused)
        runtime=$state/runtime-staged-fused
        [[ -x "$state/build-fused/strata" && -s "$runtime/edge0/models/edge0-35b-qwen4.json" ]] || {
            echo "Run build-fused.sh to install staged fused prefill." >&2
            exit 1
        }
        ;;
    *)
        echo "EDGE0_QWEN4_NX_PREFILL must be legacy or staged-fused." >&2
        exit 1
        ;;
esac
export PYTHONPATH="$runtime/terminal${PYTHONPATH:+:$PYTHONPATH}"
exec "$state/launcher/build/cpu/bin/edge0-infer" serve --model "$assets" \
    --alias edge0-35b-qwen4 --device cuda:0 --context 2048 \
    --host 127.0.0.1 --port "$port" --strata-dir "$runtime" \
    --strata-python "$state/.venv/bin/python" --model-option ple-io=direct "$@"
