#!/usr/bin/env python3
"""Launch a matched multimodal target/draft pair through the Edge0 service interface."""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import struct
import tempfile

Q35 = "Qwen3.5-35B-A3B"
Q4 = "Qwen4-35B-A3B"
G4 = "gemma-4-26B-A4B-it"
Q35_DRAFT = "modal-labs/Qwen3.5-35B-A3B-DFlash"
Q4_DRAFT = "RadixArk/Qwen4-35B-A3B-Dflash2"
G4_DRAFT = "z-lab/gemma-4-26B-A4B-it-DFlash"
G4_ASSISTANT = "google/gemma-4-26B-A4B-it-assistant"
G4_Q4 = "google/gemma-4-26B-A4B-it-qat-q4_0-gguf"
G4_Q4_ASSISTANT = "unsloth/gemma-4-26B-A4B-it-qat-GGUF/MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf"
SGLANG = "mirror.ccs.tencentyun.com/lmsysorg/sglang@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd"
QWEN4_VLLM = "mirror.ccs.tencentyun.com/vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286"
SETS = {
    "qwen4-nx-mtp": (Q4, "edge0", "mtp", 2),
    "qwen4-nx-dflash2": (Q4, "edge0", "dflash2", 5),
    "qwen35-dflash": (Q35, "sglang", "dflash", 15),
    "qwen4-dflash2": (Q4, "sglang", "dflash2", 7),
    "qwen4-mtp": (Q4, "qwen4-vllm", "mtp", 3),
    "gemma4-dflash": (G4, "sglang", "dflash", 15),
    "gemma4-assistant": (G4, "vllm", "assistant", 3),
    "gemma4-q4-assistant": (G4, "llama.cpp", "assistant", 3),
}
HF_DRAFTS = {
    (Q35, "dflash"): (Q35_DRAFT, "DFlashDraftModel", (1, 6, 11, 16, 22, 27, 32, 37), 16, 248077),
    (Q4, "dflash2"): (Q4_DRAFT, "DFlash2DraftModel", (19, 23, 27, 31, 35), 8, 248077),
    (G4, "dflash"): (G4_DRAFT, "DFlashDraftModel", (1, 6, 11, 17, 22, 27), 16, 4),
    (G4, "assistant"): (G4_ASSISTANT, "Gemma4AssistantForCausalLM", (), 0, 0),
}
MODEL_TYPES = {Q35: "qwen3_5_moe", Q4: "qwen4_moe", G4: "gemma4"}
MODEL_SHAPES = {Q35: (2048, 40, 248320, 256), Q4: (2048, 40, 248320, 256),
                G4: (2816, 30, 262144, 128)}


def load_json(path):
    with path.open() as stream:
        return json.load(stream)


def require_file(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"missing or empty file: {path}")
    return str(path)


def require_executable(path):
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"runtime is not executable: {path}")
    return str(path)


def check_hf(path, target):
    cfg = load_json(path / "config.json")
    model_type = MODEL_TYPES[target]
    if cfg.get("model_type") != model_type:
        raise ValueError(f"{path}: expected target model_type {model_type}")
    if not cfg.get("vision_config"):
        raise ValueError(f"{path}: missing vision config")
    weights = path / "model.safetensors.index.json"
    members = set(load_json(weights)["weight_map"].values()) if weights.is_file() else {"model.safetensors"}
    for member in members:
        require_file(path / member)
    text = cfg.get("text_config", cfg)
    shape = tuple(text.get(key) for key in ("hidden_size", "num_hidden_layers", "vocab_size", "num_experts"))
    if shape != MODEL_SHAPES[target]:
        raise ValueError(f"{path}: incompatible target geometry {shape}")
    return cfg


def hf_draft(root, target, method):
    repo, arch, taps, block, mask = HF_DRAFTS[target, method]
    path = root / repo
    cfg = load_json(path / "config.json")
    require_file(path / "model.safetensors")
    if arch not in cfg.get("architectures", []):
        raise ValueError(f"{repo}: expected {arch}")
    if taps:
        settings = cfg.get("dflash_config", {})
        actual = (tuple(settings.get("target_layer_ids", [])),
                  settings.get("block_size", cfg.get("block_size")),
                  settings.get("mask_token_id"))
        if actual != (taps, block, mask):
            raise ValueError(f"{repo}: incompatible target layers, block size, or mask token: {actual}")
    return path, block


def gguf(path):
    require_file(path)
    with path.open("rb") as stream:
        if stream.read(4) != b"GGUF":
            raise ValueError(f"{path}: expected a GGUF checkpoint")
    return str(path)


def qwen4_dflash2_pack(path):
    require_file(path)
    with path.open("rb") as stream:
        header = stream.read(12)
        if len(header) != 12:
            raise ValueError(f"{path}: truncated DF2P header")
        magic, version, length = struct.unpack("<4sII", header)
        if magic != b"DF2P" or version != 1 or not 0 < length <= 1 << 20:
            raise ValueError(f"{path}: expected a DF2P v1 pack")
        index = stream.read(length).decode("ascii")
    config = {}
    tensors = 0
    size = path.stat().st_size - 12 - length
    for line in index.splitlines():
        fields = line.split()
        if fields[:1] == ["cfg"] and len(fields) == 3:
            config[fields[1]] = fields[2]
        elif fields[:1] == ["t"] and len(fields) == 7:
            offset, count = map(int, fields[-2:])
            if offset < 0 or count <= 0 or offset + count > size:
                raise ValueError(f"{path}: truncated tensor {fields[1]}")
            tensors += 1
    if (tensors != 81 or config.get("hidden") != "2048" or config.get("block") != "8"
            or config.get("mask_token") != "248077" or config.get("taps") != "19,23,27,31,35"):
        raise ValueError(f"{path}: incompatible Qwen4 RadixArk DFlash2 geometry or taps")
    return str(path)


def qwen4_draft_vocab(path):
    require_file(path)
    if path.stat().st_size > 248320 * 4 or path.stat().st_size % 4:
        raise ValueError(f"{path}: expected Qwen4 int32 token IDs")
    ids = [token for (token,) in struct.iter_unpack("<i", path.read_bytes())]
    if len(ids) != len(set(ids)) or min(ids) < 0 or max(ids) >= 248320:
        raise ValueError(f"{path}: duplicate or out-of-range Qwen4 token IDs")
    return str(path)


def nx_cache_flags(args, root, drafter):
    if args.nx_kv_cache == "off":
        return []
    cache_root = (args.nx_kv_cache_dir or root / "kv-cache").expanduser().resolve()
    if args.nx_prefill == "staged-fused":
        cache_root = cache_root / "staged-fused"
    cache = cache_root / drafter
    existing = next(path for path in [cache, *cache.parents] if path.exists())
    if shutil.disk_usage(existing).free < (args.nx_kv_cache_mib + 1024) * 1024 ** 2:
        raise ValueError(f"{cache}: need {args.nx_kv_cache_mib} MiB for cache plus 1024 MiB free")
    if not args.check:
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    return ["--prompt-cache", "1", "--conversation-cache-mib", "384",
            "--conversation-cache-slots", "1", "--conversation-cache-min-tokens", "128",
            "--conversation-spill-dir", str(cache), "--conversation-spill-mib", str(args.nx_kv_cache_mib),
            "--session-min-free-mib", "1024", "--conversation-spill-persist"]


def edge0_command(args, env):
    root = args.nx_root.resolve()
    seed = root / "runtime-mtp-bbox"
    _, _, method, default_window = SETS[args.profile]
    registry = Path("edge0/models/edge0-35b-qwen4.json")
    config = load_json(seed / registry)
    require_file(seed / "edge0/CONTRACT")
    require_file(seed / "serve/server.py")
    engine_name = "strata-bbox-dflash2" if method == "dflash2" and not args.no_spec else "strata-bbox-graph"
    if args.nx_prefill == "staged-fused":
        engine_name = "strata-bbox-fused"
        config["env"]["STRATA_PREFILL_CUDA_GRAPH"] = "0"
        config["env"]["STRATA_PF_FUSED"] = "1"
    binary = require_executable(root / "build" / engine_name)
    launcher = require_executable(root / "launcher/build/cpu/bin/edge0-infer")
    python = require_executable(Path.home() / "edge0-workspace/venv/bin/python")
    assets = root / "assets-compact"
    for member in (".verified", "model.gguf", "ple.gguf", "profile.bin", "vision/mmproj-BF16.gguf"):
        require_file(assets / member)
    weights = (args.nx_draft_checkpoint or root / "measurements/mtp-assets-20261208/mtp-rt").resolve()
    draft_flags = []
    if not args.no_spec and method == "mtp":
        if args.window is not None and not 2 <= args.window <= 3:
            raise ValueError("the native NX MTP verifier needs a window of 2 or 3")
        for member in ("dense.bin", "dense.txt", "experts.bin", "experts.txt"):
            require_file(weights / member)
        vocab = qwen4_draft_vocab((args.nx_draft_vocab or seed / "bbox-draft-vocab.bin").resolve())
        draft_flags = ["--mtp", str(weights), "--mtp-draft-vocab", vocab]
    elif not args.no_spec:
        if args.window == 1:
            raise ValueError("NX DFlash2 needs a window of 2 to 7")
        pack = args.nx_draft_checkpoint or root / "drafts/qwen4-radixark-dflash2.q4_0-selq4.pack"
        compact_vocab = root / "drafts/qwen4-draft-vocab-32k.bin"
        default_vocab = compact_vocab if compact_vocab.is_file() else root / "terminal/data/draft_vocab_en.bin"
        vocab = qwen4_draft_vocab((args.nx_draft_vocab or default_vocab).resolve())
        draft_flags = ["--draft", "dflash2", "--draft-model", qwen4_dflash2_pack(pack.resolve()),
                       "--draft-tap", "block-input", "--draft-fallback", "none",
                       "--mtp-draft-vocab", vocab,
                       "--draft-cap", str(args.window or default_window)]
    config["args"][config["args"].index("--spec") + 1] = str(2 if args.no_spec else args.window or default_window)
    cache_flags = nx_cache_flags(args, root, "off" if args.no_spec else method)
    if cache_flags:
        prompt_cache = config["args"].index("--prompt-cache")
        del config["args"][prompt_cache:prompt_cache + 2]
    runtime_flags = draft_flags + cache_flags
    if args.check and runtime_flags:
        print("NX engine options: " + shlex.join(runtime_flags), flush=True)
    if args.check and args.nx_prefill == "staged-fused":
        print(f"NX staged fused engine: {binary}", flush=True)
    config["exe"] = binary
    # Keep backend settings and the vision projector identical in both arms.
    if args.check:
        runtime = root / "staging/spec-<run>"
    else:
        runtime = Path(tempfile.mkdtemp(prefix="spec-", dir=root / "staging"))
        (runtime / registry).parent.mkdir(parents=True)
        shutil.copyfile(seed / "edge0/CONTRACT", runtime / "edge0/CONTRACT")
        for member in seed.iterdir():
            if member.is_symlink() and member.is_dir():
                (runtime / member.name).symlink_to(member.resolve(), target_is_directory=True)
        if runtime_flags:
            # The gateway rewrites draft options. Pass our explicit choice to the engine.
            wrapper = runtime / "strata-profile"
            wrapper.write_text(
                f'#!/bin/sh\nif [ "$1" = "--serve" ]; then\n'
                f'    exec {shlex.quote(binary)} "$@" {shlex.join(runtime_flags)}\n'
                f'fi\nexec {shlex.quote(binary)} "$@"\n'
            )
            wrapper.chmod(0o755)
            config["exe"] = str(wrapper)
        config["log"] = str(runtime / "engine.log")
        (runtime / registry).write_text(json.dumps(config, indent=2) + "\n")
        print(f"Edge0 registry and engine log: {runtime}", flush=True)
    env.update(PYTHONPATH=f"{root / 'tools'}:{runtime / 'terminal'}",
               STRATA_VIT_CUDA_GRAPH="1", EDGE0_BBOX_VISION_TILES="0")
    return [launcher, "serve", "--model", str(assets), "--alias", "edge0-35b-qwen4",
            "--device", "cuda:0", "--context", "2048", "--host", "127.0.0.1", "--port", str(args.port),
            "--strata-dir", str(runtime), "--strata-python", python, "--model-option", "ple-io=direct"]


def docker_command(args, gpu, model_path, cache):
    docker = shutil.which("docker")
    if docker is None:
        raise ValueError("Docker with NVIDIA CDI is required on the Pro5000 host for this profile")
    if not args.check:
        cache.mkdir(parents=True, exist_ok=True)
    return [docker, "run", "--rm", "--name", f"edge0-spec-{args.port}",
            f"--device=nvidia.com/gpu={gpu}", "--network", "host", "--ipc", "host",
            "-v", f"{model_path}:/model:ro", "-v", f"{cache}:/root/.cache",
            "-e", "HF_HUB_OFFLINE=1", "-e", "TRANSFORMERS_OFFLINE=1"]


def server_command(args, env):
    target, backend, method, window = SETS[args.profile]
    root = args.checkpoints.resolve()
    name = args.alias or (f"edge0-35b-{target.split('-')[0].lower()}" if target != G4 else "edge0-gemma4-26b")
    host = "127.0.0.1"
    port = str(args.port)
    if backend == "edge0":
        if args.alias or args.target or args.gpu:
            raise ValueError("the compact NX profile uses its installed alias, model and GPU")
        return edge0_command(args, env)

    if backend == "llama.cpp":
        if args.target:
            raise ValueError("the QAT Assistant profile requires the matching Google Q4 target")
        if args.gpu:
            env["CUDA_VISIBLE_DEVICES"] = args.gpu
        folder = root / G4_Q4
        command = [require_executable(args.llama or root / "llama-release-cpu/llama-server"),
                   "-m", gguf(folder / "gemma-4-26B_q4_0-it.gguf"),
                   "--mmproj", gguf(folder / "gemma-4-26B-it-mmproj.gguf"),
                   "--host", host, "--port", port, "--alias", name, "--ctx-size", "4096",
                   "--parallel", "1", "--jinja", "--no-warmup", "--flash-attn", "on",
                   "-ngl", str(args.gpu_layers), "--threads", "16", "--metrics"]
        if not args.no_spec:
            command += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(args.window or window),
                        "--model-draft", gguf(root / G4_Q4_ASSISTANT)]
        return command

    default_target = root / "google" / G4 if target == G4 else root.parent / "Qwen" / (target + "-FP8")
    model_path = (args.target or default_target).resolve()
    config = check_hf(model_path, target)
    if method == "mtp" and not args.no_spec and not config.get("text_config", config).get("mtp_num_hidden_layers"):
        raise ValueError(f"{model_path}: checkpoint config has no MTP head")
    draft = None
    block = 0
    if not args.no_spec and (target, method) in HF_DRAFTS:
        draft, block = hf_draft(root, target, method)
        if target == Q35:
            block = 8  # Serving window verified on Pro5000, within the trained 16-token block.

    gpu = args.gpu or "0"
    if backend == "qwen4-vllm":
        command = docker_command(args, gpu, model_path, root / "qwen4-cache")
        command += ["--entrypoint", "vllm", QWEN4_VLLM, "serve", "/model", "--host", host,
                    "--port", port, "--served-model-name", name, "--trust-remote-code",
                    "--gpu-memory-utilization", "0.86", "--max-model-len", "4096",
                    "--max-num-seqs", "2", "--max-num-batched-tokens", "4096",
                    "--no-enable-prefix-caching", "--disable-flashinfer-autotune",
                    "--kv-cache-dtype", "nvfp4", "--attention-config.indexer_kv_dtype", "fp8",
                    "--reasoning-parser", "qwen4"]
        if not args.no_spec:
            command += ["--speculative-config", json.dumps({
                "method": "mtp", "num_speculative_tokens": args.window or window,
                "index_share_for_mtp_iteration": True,
            })]
        return command

    if backend == "vllm":
        prefix = args.vllm_python or Path("/diff/miniconda3/envs/qwen38-fp8-vllm-cu130/bin/python")
        env.update(CUDA_VISIBLE_DEVICES=gpu, VLLM_USE_FLASHINFER_SAMPLER="0",
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        command = [require_executable(prefix), "-m", "vllm.entrypoints.openai.api_server",
                   "--model", str(model_path), "--served-model-name", name, "--host", host,
                   "--port", port, "--gpu-memory-utilization", "0.79", "--max-model-len", "4096",
                   "--max-num-seqs", "2", "--limit-mm-per-prompt", '{"image":1,"video":0}',
                   "--enforce-eager", "--no-enable-prefix-caching"]
        if not args.no_spec:
            spec = {"method": "gemma4_mtp", "model": str(draft),
                    "num_speculative_tokens": args.window or window}
            command += ["--speculative-config", json.dumps(spec)]
        return command

    if args.window:
        raise ValueError("the DFlash profile uses the checkpoint's trained block size")
    command = docker_command(args, gpu, model_path, root / "sglang-cache")
    if draft:
        command += ["-v", f"{draft}:/draft:ro"]
    command += ["--entrypoint", "python3", SGLANG, "-m", "sglang.launch_server",
                "--model-path", "/model", "--trust-remote-code", "--host", host,
                "--port", port, "--served-model-name", name, "--tp", "1",
                "--context-length", "4096", "--max-running-requests", "2",
                "--mem-fraction-static", "0.90", "--max-total-tokens", "8192",
                "--disable-radix-cache", "--disable-decode-cuda-graph",
                "--disable-prefill-cuda-graph", "--enable-metrics", "--chunked-prefill-size", "1024",
                "--reasoning-parser", {Q35: "qwen3", Q4: "qwen4", G4: "gemma4"}[target]]
    if target in (Q35, Q4):
        command += ["--linear-attn-prefill-backend", "flashinfer", "--linear-attn-decode-backend",
                    "flashinfer", "--mamba-ssm-dtype", "bfloat16"]
    if target == Q4:
        command += ["--qsa-indexer-dtype", "fp8_e4m3", "--ple-offload-embedding"]
    if draft:
        command += ["--speculative-algorithm", "DFLASH", "--speculative-draft-model-path", "/draft",
                    "--speculative-dflash-block-size", str(block), "--speculative-draft-kv-cache-dtype", "bf16"]
        if method == "dflash2":
            command.append("--speculative-use-block-verification")
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=SETS)
    parser.add_argument("--check", action="store_true", help="validate files and print the launch command")
    parser.add_argument("--no-spec", action="store_true", help="run the target without the draft")
    parser.add_argument("--port", type=int, default=18096)
    parser.add_argument("--alias")
    parser.add_argument("--window", type=int, choices=range(1, 8))
    parser.add_argument("--gpu", choices=tuple(str(i) for i in range(8)))
    parser.add_argument("--gpu-layers", type=int, default=0, help="llama.cpp GPU offload")
    parser.add_argument("--target", type=Path, help="alternate local checkpoint of the same model")
    parser.add_argument("--checkpoints", type=Path, default=Path("/diff/models/edge0-spec-modelscope"))
    parser.add_argument("--nx-root", type=Path, default=Path.home() / "edge0-qwen4-nx")
    parser.add_argument("--nx-prefill", choices=("legacy", "staged-fused"), default="legacy",
                        help="opt in to the Top-4 Strata staged fused prefill engine on NX")
    parser.add_argument("--nx-draft-checkpoint", type=Path, help="local native MTP directory or DFlash2 DF2P pack")
    parser.add_argument("--nx-draft-vocab", type=Path, help="override the target token subset (binary int32 IDs)")
    parser.add_argument("--nx-kv-cache", choices=("off", "ssd"), default="off")
    parser.add_argument("--nx-kv-cache-dir", type=Path)
    parser.add_argument("--nx-kv-cache-mib", type=int, default=256)
    parser.add_argument("--vllm-python", type=Path)
    parser.add_argument("--llama", type=Path)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.gpu_layers < 0:
        parser.error("invalid port or GPU offload layer count")
    if args.no_spec and args.window:
        parser.error("--window requires speculative decoding")
    if args.no_spec and (args.nx_draft_checkpoint or args.nx_draft_vocab):
        parser.error("draft checkpoints and draft vocabularies require speculative decoding")
    if not 64 <= args.nx_kv_cache_mib <= 1024:
        parser.error("--nx-kv-cache-mib must be from 64 to 1024")
    if SETS[args.profile][1] != "edge0" and (
        args.nx_draft_checkpoint or args.nx_draft_vocab or args.nx_kv_cache != "off" or args.nx_prefill != "legacy"
    ):
        parser.error("NX engine options require a native NX profile")
    env = os.environ.copy()
    try:
        command = server_command(args, env)
        if args.check:
            print(shlex.join(command))
            return
        os.execvpe(command[0], command, env)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{args.profile}: {error}\n")


if __name__ == "__main__":
    main()
