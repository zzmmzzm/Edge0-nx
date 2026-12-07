#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
state=${EDGE0_QWEN4_NX_HOME:-"$HOME/.local/share/edge0-nx-qwen4"}
config=${XDG_CONFIG_HOME:-"$HOME/.config"}
unit=$config/systemd/user/edge0-qwen4-bbox.service
envfile=$config/edge0-nx-qwen4/server.env
[[ -x "$state/.venv/bin/python" && -x "$state/launcher/build/cpu/bin/edge0-infer" &&
   -x "$state/build/strata" && -x "$state/build-vision-cuda/bin/strata-vision" &&
   -s "$state/assets-compact/.verified" && -s "$state/assets-compact/vision/mmproj-BF16.gguf" ]] || {
    echo "Build and pack the Qwen4 runtime first." >&2
    exit 1
}
state=$(cd "$state" && pwd)
mkdir -p "$(dirname "$unit")" "$(dirname "$envfile")"
for script in serve.sh bbox-infer.py bbox-server.py; do
    if [[ "$here/$script" != "$state/$script" ]]; then
        install -m 0755 "$here/$script" "$state/$script"
    fi
done
python3 - "$unit" "$state" "$envfile" <<'PY'
from pathlib import Path
import sys

unit, state, envfile = map(Path, sys.argv[1:])
envfile_path = str(envfile).replace("%", "%%")
if "\n" in envfile_path:
    raise SystemExit("Configuration path contains a newline.")

def quote(value):
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%") + '"'

unit.write_text(
    "[Unit]\n"
    "Description=Edge0 Qwen4 35B single-image bbox service\n"
    "\n[Service]\n"
    "Type=simple\n"
    f"EnvironmentFile=-{envfile_path}\n"
    f"ExecStart=:{quote(state / '.venv/bin/python')} {quote(state / 'bbox-server.py')}\n"
    "Restart=on-failure\n"
    "RestartSec=3s\n"
    "KillMode=mixed\n"
    "TimeoutStopSec=40s\n"
    "\n[Install]\n"
    "WantedBy=default.target\n"
)
PY
systemctl --user daemon-reload
systemctl --user enable edge0-qwen4-bbox.service
systemctl --user restart edge0-qwen4-bbox.service
