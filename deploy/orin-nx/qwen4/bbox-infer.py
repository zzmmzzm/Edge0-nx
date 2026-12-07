#!/usr/bin/env python3
"""Send one fresh image to the Edge0 Qwen4 gateway and return pixel coordinates."""
import argparse
import base64
import io
import json
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen

from PIL import Image, ImageOps

PROMPT = (
    "请用紧贴可见轮廓的矩形框标出图片中的{target}。"
    "只输出 JSON 数组，如 [[x1,y1,x2,y2]]。坐标是 0–1000 的整数，"
    "分别为左、上、右、下，按原图宽高归一化。没有目标就输出 []。"
)
COORDINATES = re.compile(r"\[\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*(\]|\Z)")


def prepare(image, long_edge):
    with Image.open(image) as source:
        pixels = ImageOps.exif_transpose(source).convert("RGB")
    original_size = pixels.size
    if max(pixels.size) > long_edge:
        scale = long_edge / max(pixels.size)
        resampling = getattr(Image, "Resampling", Image)
        pixels = pixels.resize(tuple(max(1, round(v * scale)) for v in pixels.size), resampling.LANCZOS)
    data = io.BytesIO()
    pixels.save(data, "JPEG", quality=90)
    uri = "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode("ascii")
    return uri, original_size, pixels.size


def parse_first_box(raw, finish_reason, early_stop):
    if not isinstance(raw, str):
        return None
    content = re.sub(r"\A\s*```(?:json)?\s*|\s*```\s*\Z", "", raw, flags=re.I).strip()
    if content == "[]" or (content == "[" and early_stop and finish_reason == "stop"):
        return []
    found = COORDINATES.search(content)
    if found is None:
        return None
    if not found[5] and (not early_stop or finish_reason != "stop"):
        return None
    box = [int(found[i]) for i in range(1, 5)]
    if max(box) > 1000 or box[0] >= box[2] or box[1] >= box[3]:
        return None
    return [box]


def infer_image(image, target, endpoint, long_edge, early_stop=True):
    started = time.monotonic()
    uri, original, resized = prepare(image, long_edge)
    preprocess = time.monotonic() - started
    body = {
        "model": "edge0-35b-qwen4", "temperature": 0, "reasoning_effort": "none",
        "max_tokens": 96,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": uri}},
            {"type": "text", "text": PROMPT.format(target=target)},
        ]}],
    }
    if early_stop:
        body["stop"] = ["]"]
    req = Request(endpoint.rstrip("/") + "/v1/chat/completions",
                  data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=180) as res:
        response = json.load(res)
    choice = response["choices"][0]
    raw, finish = choice["message"]["content"], choice["finish_reason"]
    boxes = parse_first_box(raw, finish, early_stop)
    pixels = None if boxes is None else [
        [round(v * d / 1000) for v, d in zip(box, original * 2)] for box in boxes
    ]
    return {
        "target": target, "original_size": original,
        "input_size": resized, "bbox": pixels, "bbox_normalized": boxes,
        "finish_reason": finish, "raw": raw, "usage": response["usage"],
        "preprocess_ms": round(preprocess * 1000, 2),
        "end_to_end_ms": round((time.monotonic() - started) * 1000, 2),
    }


def infer(image, target, endpoint, long_edge, early_stop=True):
    return {"image": Path(image).name, **infer_image(image, target, endpoint, long_edge, early_stop)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("target")
    parser.add_argument("--endpoint", default="http://127.0.0.1:18096")
    parser.add_argument("--long-edge", default=448, type=int)
    parser.add_argument("--full-response", action="store_true")
    args = parser.parse_args()
    if args.long_edge <= 0:
        parser.error("--long-edge must be positive")
    result = infer(args.image, args.target, args.endpoint, args.long_edge, not args.full_response)
    if result["bbox"] is None:
        parser.exit(2, "Model response contained no valid bbox.\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
