#!/usr/bin/env python3
"""Measure the NX Qwen4 bbox path over a fixed, annotated COCO subset."""
import argparse
import base64
import json
import os
from pathlib import Path
import re
import runpy
import signal
import subprocess
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
HELPERS = runpy.run_path(str(ROOT / "bench-bbox.py"))
DECODE = re.compile(r"read in (\d+) ms .*?, (\d+) generated in (\d+) ms")
VISION = re.compile(r"\[edge0 vision benchmark\] tokens=(\d+) encode_ms=([\d.]+)")


def appended(path, offset):
    with path.open("rb") as file:
        file.seek(offset)
        return file.read().decode(errors="replace")


def iou(pred, truth):
    left, top = max(pred[0], truth[0]), max(pred[1], truth[1])
    right, bottom = min(pred[2], truth[2]), min(pred[3], truth[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    pred_area = (pred[2] - pred[0]) * (pred[3] - pred[1])
    truth_area = (truth[2] - truth[0]) * (truth[3] - truth[1])
    return intersection / (pred_area + truth_area - intersection)


def run_case(case, images, output, engine_log):
    server_log = output / "server.log"
    engine_offset = engine_log.stat().st_size if engine_log.exists() else 0
    server_offset = server_log.stat().st_size
    result = HELPERS["evaluate"](images / case["file"], case["target"], tuple(case["size"]), 1)
    engine = appended(engine_log, engine_offset)
    server = appended(server_log, server_offset)
    decode = DECODE.findall(engine)
    vision = VISION.findall(server)
    if len(decode) != 1 or len(vision) != 1:
        raise RuntimeError(f"Missing unambiguous diagnostics for {case['file']}: {decode}, {vision}")
    prefill_ms, tokens, decode_ms = map(int, decode[0])
    image_tokens, vision_ms = vision[0]
    pred = result["normalized_boxes"]
    gt = case["gt_bbox_normalized"]
    overlap = round(iou(pred[0], gt), 4) if gt and pred else (0 if gt else None)
    return {
        **case, **result, "vision_tokens": int(image_tokens), "vision_ms": float(vision_ms),
        "prefill_ms": prefill_ms, "decode_tokens": tokens, "decode_ms": decode_ms,
        "decode_tps": round(tokens * 1000 / decode_ms, 2) if decode_ms else None,
        "iou": overlap, "negative_correct": pred == [] if gt is None else None,
    }


def original_image_probe(image, output, text_runs=0):
    home = Path(os.environ.get("EDGE0_ORIGINAL_NX_ROOT", Path.home() / "edge0-workspace"))
    endpoint = "http://127.0.0.1:18097"
    output.mkdir(parents=True, exist_ok=True)
    body = {
        "model": "edge0-35b-original", "max_tokens": 16, "temperature": 0,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {
                "url": "data:image/jpeg;base64," + base64.b64encode(image.read_bytes()).decode(),
            }},
            {"type": "text", "text": "标出图中的狗，只输出 bbox。"},
        ]}],
    }
    with (output / "original-server.log").open("w") as log:
        p = subprocess.Popen([
            str(home / "edge0-infer/build/cpu/bin/edge0-infer"), "serve",
            "--model", str(home / "assets-35b"), "--alias", "edge0-35b-original",
            "--host", "127.0.0.1", "--port", "18097", "--device", "cpu",
            "--threads", "8", "--prefill-threads", "8", "--context", "2048",
            "--prefill-chunk", "128", "--model-option", "prefill_ahead_min_tokens=1024",
            "--temperature", "0", "--presence-penalty", "0", "--thinking", "off", "--no-warmup",
        ], start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(120):
                if p.poll() is not None:
                    raise RuntimeError(f"Original Edge0 serve exited with {p.returncode}")
                try:
                    with urlopen(endpoint + "/health", timeout=2) as res:
                        health = json.load(res)
                    break
                except OSError:
                    time.sleep(0.5)
            else:
                raise TimeoutError("Original Edge0 serve did not start")
            req = Request(endpoint + "/v1/chat/completions", data=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
            try:
                with urlopen(req, timeout=90) as res:
                    status, content = res.status, res.read().decode()
            except HTTPError as e:
                status, content = e.code, e.read().decode()
            result = {"health": health, "status": status, "response": content}
            (output / "original-image-probe.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
            print(json.dumps(result, ensure_ascii=False), flush=True)
            if text_runs:
                text_body = {
                    **body, "max_tokens": 40,
                    "messages": [{"role": "user", "content": "用四句话介绍海边灯塔的用途，直接作答。"}],
                }
                text_req = Request(req.full_url, data=json.dumps(text_body).encode(),
                                   headers={"Content-Type": "application/json"})
                with (output / "original-text-api.jsonl").open("w", buffering=1) as file:
                    for _ in range(text_runs):
                        start = time.monotonic()
                        with urlopen(text_req, timeout=120) as res:
                            record = json.load(res)
                        record["elapsed_seconds"] = round(time.monotonic() - start, 3)
                        file.write(json.dumps(record, ensure_ascii=False) + "\n")
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(timeout=25)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    labels = json.loads((args.cases / "manifest.json").read_text())["cases"]
    args.output.mkdir(parents=True)
    original_image_probe(args.cases / labels["448"][0]["file"], args.output)
    with (args.output / "results.jsonl").open("w", buffering=1) as file:
        for cap, runtime, engine_log in (
            (300, "vision-runtime", "edge0-vision-engine.log"),
            (128, "vision-runtime-128", "edge0-vision-128-engine.log"),
        ):
            out = args.output / str(cap)
            with HELPERS["vision_session"](out, ROOT / runtime, {"EDGE0_VISION_BENCH": "1"}):
                for edge in (224, 448, 640):
                    for case in labels[str(edge)]:
                        result = run_case(case, args.cases, out, ROOT / engine_log)
                        result.update(vision_token_cap=cap, input_long_edge=edge)
                        line = json.dumps(result, ensure_ascii=False)
                        file.write(line + "\n")
                        print(line, flush=True)


if __name__ == "__main__":
    main()
