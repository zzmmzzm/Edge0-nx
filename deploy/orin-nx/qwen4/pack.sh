#!/usr/bin/env bash
set -euo pipefail

state=${EDGE0_QWEN4_NX_HOME:-"$HOME/.local/share/edge0-nx-qwen4"}
upstream=${QWEN4_GGUF_BASE_URL:-https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main}
python=$state/.venv/bin/python
tools=$state/strata-src/terminal/tools
assets=$state/assets-compact
downloads=$state/downloads
[[ -x "$python" && -f "$tools/iq_pack.py" ]] || { echo "Run build.sh first." >&2; exit 1; }
mkdir -p "$downloads"
exec 9>"$state/pack.lock"
flock 9
if [[ -f "$assets/.verified" ]]; then exit 0; fi
[[ ! -e "$assets" ]] || { echo "Expected an empty destination at $assets" >&2; exit 1; }

download() {
    local remote=$1 expected=$2 file=$3
    if [[ ! -f "$file" ]]; then
        curl --fail --location --retry 3 --continue-at - --output "$file.partial" "$upstream/$remote"
        printf '%s  %s\n' "$expected" "$file.partial" | sha256sum -c -
        mv "$file.partial" "$file"
    else
        printf '%s  %s\n' "$expected" "$file" | sha256sum -c -
    fi
}
tier=UD-IQ2_XXS
prefix=Qwen4-35B-A3B-UD-IQ2_XXS
trunk=$prefix-00001-of-00002.gguf
ple=$prefix-00002-of-00002.gguf
download "$tier/$trunk" 514843cfeff9b3d621db01b91ede4607b8796b2a3ad84a22120914bbc1cfa295 "$downloads/$trunk"
download "$tier/$ple" 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4 "$downloads/$ple"
download mmproj-BF16.gguf db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e "$downloads/mmproj-BF16.gguf"

stage=$(mktemp -d "$state/pack-stage.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
"$python" "$tools/qwen4_split_gguf.py" --gguf "$downloads/$trunk" --out "$stage/model.gguf"
"$python" "$tools/iq_pack.py" --gguf "$stage/model.gguf" --out "$stage" --compat-bf16
"$python" "$tools/qwen4_neutral_profile.py" "$stage/profile.bin"
printf '%s\n' '{"model_name":"edge0-35b-qwen4"}' >"$stage/model.json"
mkdir "$stage/vision"
ln "$downloads/$ple" "$stage/ple.gguf"
ln "$downloads/mmproj-BF16.gguf" "$stage/vision/mmproj-BF16.gguf"
(cd "$stage" && sha256sum model.gguf ple.gguf dense.bin vision/mmproj-BF16.gguf >.verified)
mv "$stage" "$assets"
