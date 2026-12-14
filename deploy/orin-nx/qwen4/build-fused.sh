#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
state=${EDGE0_QWEN4_NX_HOME:-"$HOME/.local/share/edge0-nx-qwen4"}
jobs=${EDGE0_QWEN4_BUILD_JOBS:-3}
cuda=${CUDACXX:-/usr/local/cuda/bin/nvcc}
revision=68d642db54d4e41054f74ff09d9d173dbcaa446d
registry=edge0/models/edge0-35b-qwen4.json
[[ $(uname -m) == aarch64 && $(uname -s) == Linux ]] || {
    echo "Build on a Linux aarch64 Orin NX." >&2
    exit 1
}
[[ -x "$state/launcher/build/cpu/bin/edge0-infer" && -x "$state/build-vision-cuda/bin/strata-vision" &&
   -x "$state/.venv/bin/python" && -f "$state/$registry" ]] || {
    echo "Run build.sh to install the Edge0 gateway and vision runtime first." >&2
    exit 1
}
state=$(cd "$state" && pwd)
src=$state/strata-fused-src
exec 9>"$state/build-fused.lock"
flock 9
if [[ ! -d "$src/.git" ]]; then
    git clone --depth 1 --branch v0.2.30 https://github.com/Niko1221/Strata.git "$src"
fi
[[ $(git -C "$src" rev-parse HEAD) == "$revision" ]] || {
    echo "Expected Strata revision $revision in $src." >&2
    exit 1
}
patch=$here/patches/strata-0179-top4.patch
if ! git -C "$src" apply --reverse --check --directory=engine "$patch" 2>/dev/null; then
    git -C "$src" apply --directory=engine "$patch"
fi
cmake -S "$src/engine" -B "$state/build-fused" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_CUDA=ON \
    -DCMAKE_CUDA_COMPILER="$cuda" -DCMAKE_CUDA_ARCHITECTURES=87 \
    -DCMAKE_CXX_FLAGS="-march=armv8.2-a+dotprod+fp16" -DSTRATA_BUILD_BRIDGE=OFF -DSTRATA_BUILD_TESTS=OFF
cmake --build "$state/build-fused" --target strata -j "$jobs"

"$state/.venv/bin/python" - "$state" "$registry" <<'PY'
import json
from pathlib import Path
import sys

state, registry = map(Path, sys.argv[1:])
runtime = state / "runtime-staged-fused"
(runtime / registry).parent.mkdir(parents=True, exist_ok=True)
for name in ("terminal", "serve", "build-vision-cuda"):
    link = runtime / name
    if not link.is_symlink():
        link.symlink_to(state / name, target_is_directory=True)
(runtime / "edge0/CONTRACT").write_bytes((state / "edge0/CONTRACT").read_bytes())
cfg = json.loads((state / registry).read_text())
cfg["exe"] = str(state / "build-fused/strata")
cfg["log"] = "${MODEL_DIR}/../edge0-bbox-fused-engine.log"
cfg["env"].update(STRATA_PF_FUSED="1", STRATA_PREFILL_CUDA_GRAPH="0")
pending = (runtime / registry).with_suffix(".tmp")
pending.write_text(json.dumps(cfg, indent=2) + "\n")
pending.replace(runtime / registry)
PY
install -m 0755 "$here/serve.sh" "$state/serve.sh"
