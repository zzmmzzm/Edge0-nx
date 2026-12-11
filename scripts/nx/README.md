# NX multimodal speculative decoding

`speculative.py` selects the target and drafter together and starts an OpenAI-compatible multimodal server. Existing clients send images and text to `/v1/chat/completions`. Each profile keeps its alias when speculative decoding is disabled.

| Profile | Runtime | Pair |
| --- | --- | --- |
| `qwen4-nx-mtp` | Jetson Orin NX, Edge0 + Strata + ViT | Compact Qwen4-35B-A3B and its packed MTP sidecar |
| `qwen4-nx-dflash2` | Jetson Orin NX, Edge0 + Strata + ViT | Compact Qwen4-35B-A3B and RadixArk DFlash2 |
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

The NX MTP default verifier window is 2. The installed engine accepts windows of 2 and 3. Use `--no-spec` without `--window` to run the model and vision path with drafting disabled. Each successful launch creates a `staging/spec-*` directory with the model registry and engine log. The engine reports offered and accepted drafts. In an NX MTP smoke test, the same image request offered 24 drafts and accepted 15, and offered zero with MTP disabled.

### Local DFlash2 checkpoint

Apply `patches/qwen4-dflash2-nx.patch` to the NX Strata engine source, build the `strata` target and install it as `build/strata-bbox-dflash2` under the NX root. The patch adds the Qwen4 drafter's CUDA attention geometry and sizes its convolution and rollback buffers from the pack geometry. Set `--nx-draft-checkpoint` to a compatible RadixArk-style DF2P v1 pack. To produce the smaller pack from the original safetensors and config, use the Strata terminal's `tools/dflash2_pack.py` with `--q4_0 --q4_0-selector`. Install the pack at `drafts/qwen4-radixark-dflash2.q4_0-selq4.pack` under the NX root or pass its path explicitly. The launcher uses the Qwen4 block-input tap and disables automatic MTP fallback.

```sh
python3 scripts/nx/speculative.py qwen4-nx-dflash2 --window 5 --check
python3 scripts/nx/speculative.py qwen4-nx-dflash2 --window 5 --port 18096
```

`--nx-draft-vocab` takes an optional local subset of target token IDs as little-endian int32 values. The draft can only offer tokens from this subset. The target still verifies all offered tokens. For MTP, `--nx-draft-checkpoint` takes a native directory containing the packed dense and expert tensors.

The NX smoke run used a 32,000-token subset, the Q4_0 selector pack and verifier window 5. Two image requests, with the colors exchanged between them, accepted 27 of 68 and 12 of 48 draft tokens. The engine detected that the image embeddings changed and reused zero visual-prefix tokens on the second request.

### SSD conversation snapshots

Add `--nx-kv-cache ssd` to either native profile. The engine keeps its active context in memory, parks one conversation in RAM and writes evicted snapshots asynchronously to the SSD. The default directory is `<nx-root>/kv-cache/<drafter>`, with a per-drafter 256 MiB cap and a 1 GiB disk reserve. `--nx-kv-cache-dir` selects a different filesystem and `--nx-kv-cache-mib` sets the cap. The engine matches token and image prefixes and uses model and engine fingerprints when reopening a snapshot after restart.

```sh
python3 scripts/nx/speculative.py qwen4-nx-mtp --no-spec --nx-kv-cache ssd --port 18096
```

Look for `spilled ... to the SSD tier` and `read ... back from the SSD tier` in the generated engine log. A RAM hit or a hit in the background writer is a different path. SSD snapshot support is opt-in while cold-versus-restored output parity is evaluated.

In one NX text-only test with drafting disabled, the engine reopened a 138 MiB snapshot after restart, read it in 193 ms and reused 1,107 of 1,112 tokens. Client time to first content changed from 14.21 s on the initial request to 0.64 s after restart. The two short responses differed and the restored response reached its output limit before naming the room, so this is a cache-path timing sample with an output regression.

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

The Qwen3.5 Modal DFlash and Gemma draft profiles use the listed server runtimes. NX Edge0 requires a separate matching target runtime for these checkpoint families. Gemma bbox prompts should request `[ymin,xmin,ymax,xmax]`; convert valid boxes at the caller when its interface uses `xyxy`, and pass `null` through.
