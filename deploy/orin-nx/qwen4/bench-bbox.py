#!/usr/bin/env python3
"""Measure image-to-box responses from the Qwen4 Edge0 gateway on Orin NX."""
import argparse
import base64
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
PORT = 18096
MODEL = "edge0-35b-qwen4"
CASES = (
    ("giant_panda.jpeg", "大熊猫", (1000, 1000)),
    ("red_panda.jpeg", "小熊猫", (1000, 747)),
    ("woman_and_dog.jpeg", "狗", (2048, 1365)),
    ("woman_and_dog.jpeg", "穿格子衬衫的女人", (2048, 1365)),
    ("red_panda.jpeg", "自行车", (1000, 747)),
)


def request(path, body=None, timeout=3):
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    with urlopen(Request(
        f"http://127.0.0.1:{PORT}{path}", data=data,
        headers={"Content-Type": "application/json"},
    ), timeout=timeout) as res:
        return json.load(res)


def boxes_from(raw):
    content = raw.strip()
    content = re.sub(r"\A```(?:json)?\s*|\s*```\Z", "", content, flags=re.I)
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        return None
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        return None
    if len(data) == 4 and all(type(value) is int for value in data):
        data = [data]
    boxes = []
    for item in data:
        if isinstance(item, dict):
            box = item.get("bbox_2d", [item.get(k) for k in ("x1", "y1", "x2", "y2")])
        else:
            box = item
        if not isinstance(box, list) or len(box) != 4:
            return None
        if any(type(x) is not int or not 0 <= x <= 1000 for x in box):
            return None
        if box[0] >= box[2] or box[1] >= box[3]:
            return None
        boxes.append(box)
    return boxes


def evaluate(image, target, size, repeat):
    prompt = (f"请用紧贴可见轮廓的矩形框标出图片中的{target}。"
              "只输出 JSON 数组，如 [[x1,y1,x2,y2]]。坐标是 0–1000 的整数，"
              "分别为左、上、右、下，按原图宽高归一化。没有目标就输出 []。")
    encoded = base64.b64encode(image.read_bytes()).decode("ascii")
    started = time.monotonic()
    response = request("/v1/chat/completions", {
        "model": MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded}},
            {"type": "text", "text": prompt},
        ]}],
        "max_tokens": 96, "temperature": 0, "reasoning_effort": "none",
    }, timeout=240)
    elapsed = time.monotonic() - started
    choice = response["choices"][0]
    raw = choice["message"]["content"]
    boxes = boxes_from(raw) if isinstance(raw, str) else None
    pixels = None if boxes is None else [
        [round(coordinate * scale / 1000) for coordinate, scale in zip(box, size * 2)]
        for box in boxes
    ]
    return {"image": image.name, "size": size, "target": target, "repeat": repeat,
            "seconds": round(elapsed, 3), "normalized_boxes": boxes, "pixel_boxes": pixels,
            "finish_reason": choice["finish_reason"], "usage": response["usage"], "raw": raw}


@contextmanager
def vision_session(output_dir, strata_root, extra_env=None):
    output_dir.mkdir(parents=True)
    try:
        request("/health")
    except OSError:
        pass
    else:
        raise RuntimeError(f"Port {PORT} is occupied")

    with (output_dir / "server.log").open("w") as log:
        process = subprocess.Popen(
            [str(ROOT / "launcher/build/cpu/bin/edge0-infer"), "serve",
             "--model", str(ROOT / "assets-compact"), "--alias", MODEL,
             "--device", "cuda:0", "--context", "2048", "--host", "127.0.0.1",
             "--port", str(PORT), "--strata-dir", str(strata_root.resolve()),
             "--strata-python", str(ROOT / ".venv/bin/python"),
             "--model-option", "ple-io=direct"],
            cwd=ROOT, env={**os.environ, "PYTHONPATH": f"{ROOT / 'tools'}:{ROOT / 'terminal'}",
                           **(extra_env or {})},
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            for _ in range(240):
                if process.poll() is not None:
                    raise RuntimeError(f"Edge0 exited with {process.returncode}")
                try:
                    health = request("/health")
                    if health.get("loaded"):
                        break
                except OSError:
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError("Edge0 vision launch timed out")
            (output_dir / "health.json").write_text(json.dumps(health, indent=2))
            if health.get("images") is not True:
                raise RuntimeError(f"Edge0 vision endpoint reports images disabled: {health}")

            yield health
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=25)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--strata-root", type=Path, default=ROOT / "vision-runtime")
    args = parser.parse_args()
    with vision_session(args.output, args.strata_root):
        with (args.output / "results.jsonl").open("w", buffering=1) as output:
            for round_number in range(1, args.rounds + 1):
                for file, target, size in CASES:
                    result = evaluate(args.images / file, target, size, round_number)
                    line = json.dumps(result, ensure_ascii=False)
                    print(line, flush=True)
                    output.write(line + "\n")


if __name__ == "__main__":
    main()
