#!/usr/bin/env python3
"""Export an inference-only checkpoint without duplicating weight files."""

import argparse
import json
import os
from pathlib import Path

from safetensors import safe_open


CONFIG_FILES = (
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.json",
)
PRIVATE_KEYS = {"_name_or_path", "name_or_path", "_commit_hash", "_attn_implementation_autoset"}
DTYPES = {"BF16": "bfloat16", "F16": "float16", "F32": "float32"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def clean_metadata(value):
    if isinstance(value, dict):
        return {key: clean_metadata(item) for key, item in value.items() if key not in PRIVATE_KEYS}
    if isinstance(value, list):
        return [clean_metadata(item) for item in value]
    return value


def inspect_weights(source):
    index_path = source / "model.safetensors.index.json"
    index = read_json(index_path) if index_path.exists() else None
    filenames = sorted(set(index["weight_map"].values())) if index else ["model.safetensors"]
    tensors = {}
    total_size = 0
    for name in filenames:
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError("Invalid safetensors shard name")
        with safe_open(source / name, framework="pt", device="cpu") as shard:
            metadata = shard.metadata() or {}
            if metadata and metadata != {"format": "pt"}:
                raise ValueError("Unexpected weight metadata; review before publishing")
            for key in shard.keys():
                if key in tensors or (index and index["weight_map"].get(key) != name):
                    raise ValueError(f"Invalid weight index entry: {key}")
                tensor = shard.get_slice(key)
                shape, dtype = tuple(tensor.get_shape()), tensor.get_dtype()
                tensors[key] = (shape, dtype)
                size = 1
                for dim in shape:
                    size *= dim
                total_size += size * {"BF16": 2, "F16": 2, "F32": 4}[dtype]
    if index and (set(index["weight_map"]) != set(tensors) or index["metadata"]["total_size"] != total_size):
        raise ValueError("Weight index does not match the safetensors files")
    return filenames, tensors


def verify_checkpoint(source):
    import torch
    from transformers import AutoConfig, AutoProcessor, AutoTokenizer, Qwen2_5_VLForConditionalGeneration

    _, tensors = inspect_weights(source)
    config = AutoConfig.from_pretrained(source, local_files_only=True, trust_remote_code=False)
    with torch.device("meta"):
        model = Qwen2_5_VLForConditionalGeneration(config)
    expected = {key: tuple(value.shape) for key, value in model.state_dict().items()}
    actual = {key: shape for key, (shape, _) in tensors.items()}
    if config.tie_word_embeddings and "lm_head.weight" not in actual:
        expected.pop("lm_head.weight")
    if expected != actual:
        raise ValueError("Weight names or shapes do not match the model config")
    if {DTYPES[dtype] for _, dtype in tensors.values()} != {str(config.torch_dtype).removeprefix("torch.")}:
        raise ValueError("Weight dtype does not match the model config")
    declared = read_json(source / "tokenizer_config.json")["added_tokens_decoder"]
    scores = {value["content"]: int(key) for key, value in declared.items()}
    for name in [f"<score_{i}>" for i in range(101)] + [f"<{i}>" for i in range(1000)]:
        if name not in scores:
            raise ValueError(f"Missing detection token: {name}")
    for fast in (False, True):
        tokenizer = AutoTokenizer.from_pretrained(source, use_fast=fast, local_files_only=True)
        if max(tokenizer.get_vocab().values()) >= config.vocab_size:
            raise ValueError(f"Tokenizer exceeds the embedding vocabulary (use_fast={fast})")
        for key, value in declared.items():
            if tokenizer.encode(value["content"], add_special_tokens=False) != [int(key)]:
                raise ValueError(f"Token ID changed: {value['content']} (use_fast={fast})")
        for key in ("eos_token_id", "pad_token_id"):
            if getattr(tokenizer, key) != getattr(config, key):
                raise ValueError(f"Config/tokenizer mismatch: {key}")
    processor = AutoProcessor.from_pretrained(source, local_files_only=True, use_fast=True)
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Detect objects."}]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    if "<|vision_start|><|image_pad|><|vision_end|>" not in prompt:
        raise ValueError("The processor chat template is missing image tokens")
    if tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) != prompt:
        raise ValueError("Processor/tokenizer chat templates differ")
    return {"tensors": len(tensors), "dtypes": sorted({dtype for _, dtype in tensors.values()}), "detection_tokens": 1101}


def initialize_scores(tokenizer_config):
    declared = tokenizer_config["added_tokens_decoder"]
    token_ids = {token["content"]: int(key) for key, token in declared.items()}
    coordinate_ids = [token_ids[f"<{i}>"] for i in range(1000)]
    start = coordinate_ids[0] - 101
    if start < 0 or coordinate_ids != list(range(start + 101, start + 1101)):
        raise ValueError("Expected 1000 consecutive coordinate token IDs")
    special = tokenizer_config.setdefault("additional_special_tokens", [])
    for i in range(101):
        name, token_id = f"<score_{i}>", start + i
        if str(token_id) in declared and declared[str(token_id)]["content"] != name:
            raise ValueError(f"Score token would replace an existing special token: {token_id}")
        declared[str(token_id)] = {"content": name, "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True}
        if name not in special:
            special.append(name)


def canonical_tokenizer(backend, declared):
    from tokenizers import Tokenizer

    backend["added_tokens"] = [{"id": int(key), **token} for key, token in sorted(declared.items(), key=lambda item: int(item[0]))]
    vocab = backend["model"]["vocab"]
    original_tokens = {token_id: token for token, token_id in vocab.items()}
    # Detection tokens replace the rare vocabulary entries used during training.
    for key, token in declared.items():
        token_id = int(key)
        if token_id in original_tokens:
            del vocab[original_tokens[token_id]]
            vocab[token["content"]] = token_id
    merges = []
    for pair in backend["model"]["merges"]:
        left, right = pair.split(" ") if isinstance(pair, str) else pair
        if left in vocab and right in vocab and left + right in vocab:
            merges.append([left, right])
    backend["model"]["merges"] = merges
    repaired = Tokenizer.from_str(json.dumps(backend))
    for key, token in declared.items():
        if repaired.token_to_id(token["content"]) != int(key):
            raise ValueError(f"Cannot preserve token ID: {token['content']}")
    return repaired, vocab, merges


def export_checkpoint(source, output, initialize_score_tokens=False):
    from transformers import AutoTokenizer

    source, output = source.resolve(), output.resolve()
    if source == output or output.exists():
        raise ValueError("Output must be a new directory, separate from the source checkpoint")
    filenames, tensors = inspect_weights(source)
    dtypes = {dtype for _, dtype in tensors.values()}
    if len(dtypes) != 1:
        raise ValueError("Mixed weight dtypes require an explicit config review")
    dtype = DTYPES[next(iter(dtypes))]
    configs = {name: clean_metadata(read_json(source / name)) for name in CONFIG_FILES if (source / name).is_file()}
    configs["config.json"]["torch_dtype"] = dtype
    configs["config.json"]["vision_config"]["torch_dtype"] = dtype
    template = configs.get("chat_template.json", {}).get("chat_template")
    if template:
        configs["tokenizer_config.json"]["chat_template"] = template
    if initialize_score_tokens:
        initialize_scores(configs["tokenizer_config.json"])
    fast = AutoTokenizer.from_pretrained(source, use_fast=True, local_files_only=True)
    repaired, vocab, merges = canonical_tokenizer(json.loads(fast.backend_tokenizer.to_str()), configs["tokenizer_config.json"]["added_tokens_decoder"])
    output.mkdir(parents=True)
    for name in filenames:
        os.link(source / name, output / name)
    if (source / "model.safetensors.index.json").is_file():
        index = read_json(source / "model.safetensors.index.json")
        write_json(output / "model.safetensors.index.json", {"metadata": {"total_size": index["metadata"]["total_size"]}, "weight_map": index["weight_map"]})
    for name, data in configs.items():
        write_json(output / name, data)
    write_json(output / "vocab.json", vocab)
    (output / "merges.txt").write_text("#version: 0.2\n" + "".join(f"{left} {right}\n" for left, right in merges), encoding="utf-8")
    repaired.save(str(output / "tokenizer.json"))
    return verify_checkpoint(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--initialize-score-tokens", action="store_true", help="Remap 101 rare token IDs preceding coordinate tokens; retain their existing weights")
    args = parser.parse_args()
    if args.verify_only:
        if args.output is not None or args.initialize_score_tokens:
            parser.error("--verify-only accepts only the source directory")
        result = verify_checkpoint(args.source)
    else:
        if args.output is None:
            parser.error("an output directory is required")
        result = export_checkpoint(args.source, args.output, args.initialize_score_tokens)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
