#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../../.." && pwd)
state=${EDGE0_QWEN4_NX_HOME:-"$HOME/.local/share/edge0-nx-qwen4"}
jobs=${EDGE0_QWEN4_BUILD_JOBS:-3}
cuda=${CUDACXX:-/usr/local/cuda/bin/nvcc}
strata_rev=117c554a849ee34b46be7055de552d32fb1aa2b1
[[ $(uname -m) == aarch64 && $(uname -s) == Linux ]] || {
    echo "Build on a Linux aarch64 Orin NX." >&2
    exit 1
}
mkdir -p "$state"
state=$(cd "$state" && pwd)
src=$state/strata-src

if [[ ! -d "$src/.git" ]]; then
    git clone --depth 1 --branch v0.2.27 https://github.com/Niko1221/Strata.git "$src"
fi
[[ $(git -C "$src" rev-parse HEAD) == "$strata_rev" ]] || {
    echo "Expected Strata revision $strata_rev in $src" >&2
    exit 1
}
for change in top4-baseline compact-iq2-cuda qwen4-native-vision vision-matrix-telemetry; do
    patch="$here/patches/$change.patch"
    if git -C "$src" apply --reverse --check "$patch" 2>/dev/null; then
        continue
    fi
    git -C "$src" apply "$patch"
done

python3 -m venv "$state/.venv"
python=$state/.venv/bin/python
"$python" -m pip install numpy jinja2 regex requests pillow
cxx=-march=armv8.2-a+dotprod+fp16
cmake -S "$src/engine" -B "$state/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_CUDA=ON \
    -DCMAKE_CUDA_COMPILER="$cuda" -DCMAKE_CUDA_ARCHITECTURES=87 -DCMAKE_CXX_FLAGS="$cxx"
cmake --build "$state/build" --target strata -j "$jobs"
cmake -S "$src/terminal/tools/vision" -B "$state/build-vision-cuda" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=OFF -DSTRATA_VISION_CUDA=ON \
    -DCMAKE_CUDA_COMPILER="$cuda" -DCMAKE_CUDA_ARCHITECTURES=87 -DCMAKE_CXX_FLAGS="$cxx"
cmake --build "$state/build-vision-cuda" --target strata-vision -j "$jobs"
cmake -S "$src/terminal/tools/vision" -B "$state/build-vision-cpu" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=OFF -DCMAKE_CXX_FLAGS="$cxx"
cmake --build "$state/build-vision-cpu" --target strata-vision -j "$jobs"
(
    cd "$repo/edge0-infer"
    cmake --preset cpu -B "$state/launcher/build/cpu" -DMOE_BUILD_TESTS=OFF -DMOE_BUILD_EXAMPLES=OFF
    cmake --build "$state/launcher/build/cpu" --target edge0-infer -j "$jobs"
)

ln -sfn "$src/terminal" "$state/terminal"
ln -sfn terminal/serve "$state/serve"
mkdir -p "$state/edge0/models"
printf '5\n' >"$state/edge0/CONTRACT"
cp "$here/runtime.json" "$state/edge0/models/edge0-35b-qwen4.json"
"$python" - "$state" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
config = Path("edge0/models/edge0-35b-qwen4.json")
base = json.loads((root / config).read_text())
for variant, budget in (("vision-runtime", 300), ("vision-runtime-128", 128)):
    runtime = root / variant
    (runtime / config).parent.mkdir(parents=True, exist_ok=True)
    (runtime / "edge0/CONTRACT").write_text("5\n")
    for name in ("build", "serve", "terminal", "build-vision-cpu", "build-vision-cuda"):
        link = runtime / name
        if not link.is_symlink():
            link.symlink_to(root / name, target_is_directory=True)
    cfg = json.loads(json.dumps(base))
    cfg["args"][cfg["args"].index("--prefill") + 1] = "32"
    cfg["vision"].update(exe="${STRATA_DIR}/build-vision-cpu/bin/strata-vision", gpu=False, max_tokens=budget)
    suffix = "" if budget == 300 else "-128"
    cfg["log"] = "${MODEL_DIR}/../edge0-vision" + suffix + "-engine.log"
    (runtime / config).write_text(json.dumps(cfg, indent=2) + "\n")
PY
install -m 0755 "$here"/{serve.sh,bbox-infer.py,bbox-server.py,install-service.sh,bench-bbox.py,bench-fresh-pipeline.py,bench-nx.py,bench-vision-matrix.py} "$state/"
