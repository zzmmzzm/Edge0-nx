"""Build a standalone Edge0 runtime profile with a box-specific MTP draft head."""

import argparse
import json
from pathlib import Path
import re
import shlex
import struct
import tempfile

MODEL_CONFIG = Path("edge0/models/edge0-35b-qwen4.json")
BOX_SYNTAX = re.compile(rb'[0-9\s\[\]{},:"_.-]+')


def box_draft_ids(tokenizer_dir):
    metadata = json.loads((tokenizer_dir / "tokenizer.json").read_text(encoding="utf-8"))
    vocabulary = json.loads((tokenizer_dir / "vocab.json").read_text(encoding="utf-8"))
    if metadata["model"] != "gpt2" or metadata["pre"] != "qwen4":
        raise ValueError("expected the Qwen4 byte-level BPE tokenizer")

    # GPT-2 BPE first keeps printable bytes, then maps the remaining bytes
    # to unused Unicode code points. These characters are vocabulary keys.
    printable = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    printable_set = set(printable)
    byte_to_char = {value: chr(value) for value in printable}
    for index, value in enumerate(value for value in range(256) if value not in printable_set):
        byte_to_char[value] = chr(256 + index)
    char_to_byte = {character: value for value, character in byte_to_char.items()}
    ids = {metadata["special_ids"]["tokenizer.ggml.eos_token_id"]}

    for key, token_id in vocabulary.items():
        if all(character in char_to_byte for character in key):
            raw = bytes(char_to_byte[character] for character in key)
            if BOX_SYNTAX.fullmatch(raw):
                ids.add(token_id)

    # The response parser accepts bare arrays and JSON code fences.
    fence = chr(96) * 3
    fragments = ("bbox", "bbox_2d", "bbox_", "_2d", "label", "json", "null", "b", "d",
                 "json\n", fence, fence + "json", fence + "\n", "\n" + fence)
    for fragment in fragments:
        for prefix in ("", " ", "\n"):
            key = "".join(byte_to_char[value] for value in (prefix + fragment).encode())
            if key in vocabulary:
                ids.add(vocabulary[key])

    full_vocab_size = metadata["vocab_size"]
    required = {vocabulary[character] for character in "0123456789[],"}
    if not required <= ids or not all(0 <= token_id < full_vocab_size for token_id in ids):
        raise ValueError("invalid bbox vocabulary")
    return sorted(ids), full_vocab_size


def prepare_runtime(source, mtp, tokenizer, output, expert_cache):
    source, mtp, tokenizer, output = (path.resolve() for path in (source, mtp, tokenizer, output))
    if output.exists():
        raise FileExistsError(output)
    if not all((mtp / name).is_file() for name in ("dense.bin", "dense.txt", "experts.bin", "experts.txt")):
        raise ValueError(f"incomplete Strata MTP runtime: {mtp}")
    config = json.loads((source / MODEL_CONFIG).read_text(encoding="utf-8"))
    executable = Path(config["exe"])
    if not executable.is_absolute() or not executable.is_file():
        raise ValueError("source runtime must name an existing absolute engine binary")
    if config.get("arch") != "qwen4exp_q4_lite" or not config.get("vision"):
        raise ValueError("source runtime must be a Qwen4 multimodal profile")
    args = config["args"]
    if "--mtp" in args or config.get("qwen4_mtp") or int(args[args.index("--spec") + 1]) < 2:
        raise ValueError("source profile must have a verification window and no existing MTP sidecar")
    if expert_cache is not None:
        args[args.index("--expert-cache") + 1] = str(expert_cache)
    config.setdefault("env", {})["STRATA_MTP_FULL_HEAD"] = "0"

    ids, vocab_size = box_draft_ids(tokenizer)
    vocabulary_path = output / "bbox-draft-vocab.bin"
    launcher_path = output / "strata-bbox-mtp"
    config["exe"] = str(launcher_path)
    config["log"] = str(output / "engine.log")
    command = shlex.quote(str(executable))
    mtp_arg = shlex.quote(str(mtp))
    vocab_arg = shlex.quote(str(vocabulary_path))
    launcher = (
        '#!/bin/sh\n'
        'if [ "$1" = "--serve" ]; then\n'
        f'    exec {command} "$@" --mtp {mtp_arg} --mtp-draft-vocab {vocab_arg}\n'
        'fi\n'
        f'exec {command} "$@"\n'
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp_dir:
        staging = Path(temp_dir) / "runtime"
        staging.mkdir()
        for entry in source.iterdir():
            if entry.name != "edge0":
                (staging / entry.name).symlink_to(entry.resolve(), target_is_directory=entry.is_dir())
        (staging / MODEL_CONFIG).parent.mkdir(parents=True)
        contract = Path("edge0/CONTRACT")
        (staging / contract).write_bytes((source / contract).read_bytes())
        (staging / MODEL_CONFIG).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        (staging / vocabulary_path.name).write_bytes(struct.pack(f"<{len(ids)}i", *ids))
        wrapper = staging / launcher_path.name
        wrapper.write_text(launcher, encoding="utf-8")
        wrapper.chmod(0o755)
        staging.rename(output)
    return len(ids), vocab_size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="existing NX Qwen4 multimodal runtime")
    parser.add_argument("--mtp", type=Path, required=True, help="Strata Qwen4 MTP sidecar directory")
    parser.add_argument("--tokenizer", type=Path, required=True, help="tokenizer directory for the target checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="new local runtime directory")
    parser.add_argument("--expert-cache", type=int, help="override the target expert-cache slot count")
    args = parser.parse_args()
    if args.expert_cache is not None and args.expert_cache < 0:
        parser.error("--expert-cache must be nonnegative")
    selected, full = prepare_runtime(args.source, args.mtp, args.tokenizer, args.output, args.expert_cache)
    print(f"{args.output}: draft head uses {selected} of {full} token rows")


if __name__ == "__main__":
    main()
