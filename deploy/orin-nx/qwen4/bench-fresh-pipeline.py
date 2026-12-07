#!/usr/bin/env python3
"""Compare original and accelerated image-to-box runs on an NX."""
import argparse
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
MATRIX = runpy.run_path(str(ROOT / "bench-vision-matrix.py"))
BBOX = runpy.run_path(str(ROOT / "bbox-infer.py"))
BASE = ROOT / "vision-runtime"


def runtime_for(name, chunk, gpu, output):
    path = output / f"runtime-{name}"
    config = Path("edge0/models/edge0-35b-qwen4.json")
    (path / config).parent.mkdir(parents=True)
    for entry in ("serve", "build", "terminal", "build-vision-cpu", "build-vision-cuda"):
        (path / entry).symlink_to(ROOT / entry, target_is_directory=True)
    (path / "edge0/CONTRACT").write_bytes((BASE / "edge0/CONTRACT").read_bytes())
    cfg = json.loads((BASE / config).read_text())
    cfg["args"][cfg["args"].index("--prefill") + 1] = str(chunk)
    cfg["vision"]["gpu"] = gpu
    if gpu:
        cfg["vision"]["exe"] = "${STRATA_DIR}/build-vision-cuda/bin/strata-vision"
    log = (output / f"{name}-engine.log").resolve()
    cfg["log"] = str(log)
    (path / config).write_text(json.dumps(cfg, indent=2))
    return path, log


def main():
    profiles = {
        "baseline": (32, False, False, 448),
        "cpu": (256, False, True, 448),
        "gpu": (256, True, True, 448),
        "gpu-320": (256, True, True, 320),
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", action="append", choices=profiles,
                        help="Profile to run, repeat to select several.")
    args = parser.parse_args()
    rows = json.loads((args.cases / "manifest.json").read_text())
    args.output.mkdir(parents=True)
    with (args.output / "results.jsonl").open("w", buffering=1) as stream:
        for name in args.profile or ("baseline", "cpu", "gpu"):
            chunk, gpu, early_stop, long_edge = profiles[name]
            runtime, engine_log = runtime_for(name, chunk, gpu, args.output)
            out = args.output / name
            with MATRIX["HELPERS"]["vision_session"](out, runtime, {"EDGE0_VISION_BENCH": "1"}):
                server_log = out / "server.log"
                for case in rows:
                    off_e = engine_log.stat().st_size
                    off_s = server_log.stat().st_size
                    result = BBOX["infer"](
                        args.cases / case["file"], case["target"], "http://127.0.0.1:18096",
                        long_edge, early_stop,
                    )
                    elapsed = MATRIX["DECODE"].findall(MATRIX["appended"](engine_log, off_e))
                    vision = MATRIX["VISION"].findall(MATRIX["appended"](server_log, off_s))
                    if len(elapsed) != 1 or len(vision) != 1:
                        raise RuntimeError(f"Unexpected timing data for {case['file']}: {elapsed}, {vision}")
                    prefill, n, decode = map(int, elapsed[0])
                    ntok, encoder = vision[0]
                    truth = case["ground_truth"]
                    pred = result["bbox_normalized"]
                    score = MATRIX["iou"](pred[0], truth) if truth and pred else (0 if truth else None)
                    data = {**case, **result, "profile": name, "input_long_edge": long_edge,
                            "early_stop": early_stop, "gpu_vision": gpu,
                            "prefill_chunk": chunk, "vision_tokens": int(ntok), "vision_ms": float(encoder),
                            "prefill_ms": prefill, "decode_tokens": n, "decode_ms": decode,
                            "iou": score, "negative_correct": pred == [] if truth is None else None}
                    line = json.dumps(data, ensure_ascii=False)
                    stream.write(line + "\n")
                    print(line, flush=True)


if __name__ == "__main__":
    main()
