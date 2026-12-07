#!/usr/bin/env python3
"""Benchmark the original Edge0 35B and the ported Qwen4 Top-4 on the same NX."""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
PROMPT = "用四句话介绍海边灯塔的用途，直接作答。"
PORT = 18096


def original(result_dir):
    workspace = Path(os.environ.get("EDGE0_ORIGINAL_NX_ROOT", Path.home() / "edge0-workspace"))
    executable = workspace / "edge0-infer/build/cpu/bin/edge0-infer"
    command = [
        str(executable), "run", "--model", str(workspace / "assets-35b"), "--device", "cpu",
        "--threads", "8", "--prefill-threads", "8", "--context", "2048",
        "--prefill-chunk", "128", "--model-option", "prefill_ahead_min_tokens=1024",
        "--model-option", "expert_slots=16", "--max-tokens", "40", "--temperature", "0",
        "--presence-penalty", "0", "--thinking", "off", "--user", PROMPT,
        "--out", str(result_dir / "original-raw"),
    ]
    started = time.monotonic()
    result = subprocess.run(command, text=True, capture_output=True, timeout=600)
    (result_dir / "original.stderr").write_text(result.stderr)
    result.check_returncode()
    data = json.loads((result_dir / "original-raw/result.json").read_text())
    data.update(answer=result.stdout, elapsed_seconds=round(time.monotonic() - started, 3))
    return data


def request(path, data=None, timeout=3):
    body = json.dumps(data).encode() if data else None
    req = Request(f"http://127.0.0.1:{PORT}{path}", data=body,
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        return json.load(response)


def qwen4(result_dir, mode, model):
    trunk = model / "model.gguf"
    ple = model / "ple.gguf"
    if not (model / ".verified").is_file() or not trunk.is_file() or not ple.is_file():
        raise RuntimeError(f"Missing the verified Qwen4 deployment in {model}")
    binary = ROOT / "build/strata"
    if not os.access(binary, os.X_OK):
        raise RuntimeError("Missing the NX Strata executable")
    storage = "--mmap-experts" if mode == "cached" else "--ssd-experts"
    args = [
        "--pack", str(model), "--native", str(trunk),
        "--native-dense-gguf", str(trunk), "--ple-gguf", str(ple),
        "--ple-io", "direct", "--ple-row-cache", "65536", storage,
        "--expert-profile", str(model / "profile.bin"), "--expert-cache", "64",
        "--prefill", "32", "--pool-workers", "6", "--spec", "2", "--suffix-draft", "0",
        "--lookup-max-t", "0", "--max-context", "2048", "--kv", "int8", "--prompt-cache", "0",
    ]
    env = {
        "STRATA_PLE_AUTO_RAM": "0", "STRATA_PREFILL_WARM": "0", "STRATA_WINDOW_WARM": "0",
        "STRATA_STAGER_RING": "12", "STRATA_STAGER_THREADS": "4", "STRATA_LOOKAHEAD": "0",
    }
    cfg = {
        "exe": str(binary), "cwd": str(ROOT / "terminal"), "args": args, "env": env,
        "tokenizer": str(model / "tokenizer"), "log": str(result_dir / "engine.log"),
        "arch": "qwen4exp_q4_lite", "model_name": "edge0-35b-qwen4", "thinking": False,
        "drafting": "off", "backend": "cuda",
    }
    config_path = result_dir / "config.json"
    config_path.write_text(json.dumps(cfg, indent=2))
    try:
        request("/health")
    except (URLError, OSError):
        pass
    else:
        raise RuntimeError("Benchmark port is already in use")
    started = time.monotonic()
    python_path = str(ROOT / "terminal")
    with (result_dir / "server.log").open("w") as log:
        server = subprocess.Popen(
            [str(ROOT / ".venv/bin/python"), str(ROOT / "terminal/serve/server.py"), "--engine", "strata",
             "--config", str(config_path), "--host", "127.0.0.1", "--port", str(PORT), "--offline"],
            env={**os.environ, "PYTHONPATH": python_path}, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            for _ in range(600):
                if server.poll() is not None:
                    raise RuntimeError("Qwen4 service exited. Inspect " + str(result_dir / "server.log"))
                try:
                    request("/health")
                    break
                except (URLError, OSError):
                    time.sleep(0.5)
            else:
                raise TimeoutError("Qwen4 service did not become healthy")
            startup = time.monotonic() - started
            responses = []
            for _ in range(2 if mode == "cached" else 1):
                start = time.monotonic()
                data = request("/v1/chat/completions", {
                    "model": "edge0-35b-qwen4", "messages": [{"role": "user", "content": PROMPT}],
                    "max_tokens": 40, "temperature": 0, "reasoning_effort": "none",
                }, timeout=1200)
                responses.append({
                    "elapsed_seconds": round(time.monotonic() - start, 3),
                    "answer": data["choices"][0]["message"]["content"],
                    "usage": data["usage"], "finish_reason": data["choices"][0]["finish_reason"],
                })
            time.sleep(0.1)
            contents = (result_dir / "engine.log").read_text()
            return {
                "mode": mode, "startup_seconds": round(startup, 3), "responses": responses,
                "summary": [s for s in contents.splitlines() if re.search(
                    r"generated in|decode expert cache hit|file tier I/O|qwen4 prerouter:", s)],
            }
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("original", "cached", "disk"))
    parser.add_argument("--assets", type=Path, default=ROOT / "assets-compact")
    args = parser.parse_args()
    folder = ROOT / "measurements" / f"{args.arm}-{time.strftime('%Y%m%d-%H%M%S')}"
    folder.mkdir(parents=True)
    print(folder, flush=True)
    data = original(folder) if args.arm == "original" else qwen4(folder, args.arm, args.assets.resolve())
    (folder / "report.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(data, ensure_ascii=False))


if __name__ == "__main__":
    main()
