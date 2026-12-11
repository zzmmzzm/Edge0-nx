# NX multimodal speculative decoding

`speculative.py` selects the target and drafter together and starts an OpenAI-compatible multimodal server. Existing clients send images and text to `/v1/chat/completions`. Each profile keeps its alias when speculative decoding is disabled.

| Profile | Runtime | Pair |
| --- | --- | --- |
| `qwen4-nx-mtp` | Jetson Orin NX, Edge0 + Strata + ViT | Compact Qwen4-35B-A3B and its packed MTP sidecar |
| `qwen35-dflash` | Pro5000, SGLang | Qwen3.5-35B-A3B FP8 and Modal DFlash |
| `qwen4-dflash2` | Pro5000, SGLang | Qwen4-35B-A3B FP8 and RadixArk DFlash2 |
| `qwen4-mtp` | Pro5000, Qwen4 vLLM image | Qwen4-35B-A3B FP8 and its built-in MTP |
| `gemma4-dflash` | Pro5000, SGLang | Gemma 4 26B-A4B BF16 and Z Lab DFlash |
| `gemma4-assistant` | Pro5000, vLLM | Gemma 4 26B-A4B BF16 and the Google BF16 Assistant |
| `gemma4-q4-assistant` | Pro5000, llama.cpp | Gemma 4 26B-A4B QAT Q4 and matched Assistant GGUF |

On NX, the launcher expects the installed assets, Edge0 launcher, ViT and engine builds under `~/edge0-qwen4-nx`. Check the files first, then start the local service.

```sh
python3 scripts/nx/speculative.py qwen4-nx-mtp --window 3 --check
python3 scripts/nx/speculative.py qwen4-nx-mtp --window 3 --port 18096
```

The default NX window is 2. Windows of 1, 2 and 3 are supported. Use `--no-spec` without `--window` to run the same model and vision path with drafting disabled. Each successful launch creates a `staging/spec-*` directory with the selected model registry and engine log. The engine reports offered and accepted drafts. In an NX smoke test, the same image request offered and accepted 24 and 15 draft tokens with MTP enabled, and offered zero with MTP disabled.

### NX runtime source

`prepare-bbox-mtp.py` prepares the box-specific draft vocabulary and per-run wrapper from an existing compact multimodal runtime and its packed MTP sidecar. On the established NX layout, the inputs are:

```sh
nx_root="$HOME/edge0-qwen4-nx"
python3 scripts/nx/prepare-bbox-mtp.py \
  --source "$nx_root/measurements/fresh-waypoint-20261207-153221/runtime-graph-fast-short-bbox" \
  --mtp "$nx_root/measurements/mtp-assets-20261208/mtp-rt" \
  --tokenizer "$nx_root/assets-compact/tokenizer" \
  --output "$nx_root/runtime-mtp-bbox" \
  --expert-cache 64
```

Run this preparation only when creating a new `runtime-mtp-bbox` directory. It rejects an existing destination. The launcher requires the prepared folder and the device launcher, engine binary, ViT and model assets. The checkpoint weights and built binaries are acquired and built separately.

`patches/edge0-infer-qwen4.patch` is the launcher patch for Edge0 revision `4d83fa7af351ca6bad4510b4612b2b7610202b54`. The other patches are source deltas taken from the deployed Strata `engine/` and `terminal/` trees and their staging counterparts on NX. Apply these to the corresponding deployment source layout. The vision patch also includes its CMake delta. The source deltas target the deployment baselines and may need rebasing on later upstream revisions.

### Server setup

The server profiles expect ModelScope snapshots under `/diff/models/edge0-spec-modelscope` and the Qwen FP8 targets under `/diff/models/Qwen`. `--checkpoints` overrides the snapshot directory. The SGLang and Qwen4 vLLM images are pinned by digest. Start each GPU profile with the desired GPU ID and a local port.

```sh
python3 scripts/nx/speculative.py qwen4-dflash2 --gpu 7 --port 18858 --check
python3 scripts/nx/speculative.py qwen4-dflash2 --gpu 7 --port 18858
```

The native Edge0 NX profile covers Qwen4 MTP. The other checkpoint pairs above were verified on the listed Pro5000 runtimes. Gemma bbox prompts should request `[ymin,xmin,ymax,xmax]`; convert valid boxes at the caller when its interface uses `xyxy`, and pass `null` through.
