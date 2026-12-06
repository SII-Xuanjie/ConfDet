import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

try:
    from safetensors.torch import safe_open, save_file
except Exception as exc:
    print(f"Missing dependency safetensors: {exc}")
    sys.exit(1)


EMBED_CANDIDATES = ("model.embed_tokens.weight", "transformer.wte.weight")
LM_HEAD_CANDIDATES = ("lm_head.weight", "model.lm_head.weight")


def load_token_map(tokenizer_config_path: Path):
    cfg = json.loads(tokenizer_config_path.read_text(encoding="utf-8"))
    added = cfg.get("added_tokens_decoder", {})
    content_to_id = {}
    for k, v in added.items():
        content = v.get("content") if isinstance(v, dict) else v
        content_to_id[content] = int(k)
    return content_to_id


def score_token_ids(content_to_id):
    ids = []
    for i in range(101):
        tid = content_to_id.get(f"<score_{i}>")
        if tid is None:
            raise ValueError(f"Missing <score_{i}> in tokenizer_config.json")
        ids.append(tid)
    return ids


def coord_token_ids(content_to_id):
    ids = []
    for i in range(1000):
        tid = content_to_id.get(f"<{i}>")
        if tid is None:
            raise ValueError(f"Missing <{i}> in tokenizer_config.json")
        ids.append(tid)
    return ids


def find_tensor_name(weight_map, candidates):
    for name in candidates:
        if name in weight_map:
            return name
    return None


def load_index(index_path: Path):
    data = json.loads(index_path.read_text(encoding="utf-8"))
    return data["weight_map"]


def ensure_same_mapping(conf_map, base_map):
    score_conf = score_token_ids(conf_map)
    score_base = score_token_ids(base_map)
    if score_conf != score_base:
        raise ValueError("score token id mapping mismatch between fine-tuned and base checkpoints")
    coord_conf = coord_token_ids(conf_map)
    coord_base = coord_token_ids(base_map)
    if coord_conf != coord_base:
        raise ValueError("coord token id mapping mismatch between fine-tuned and base checkpoints")
    if len(set(score_conf + coord_conf)) != len(score_conf) + len(coord_conf):
        raise ValueError("Score and coordinate tokens must have distinct IDs.")
    return score_conf


def validate_shard(path: Path):
    if not path.exists():
        raise FileNotFoundError(str(path))
    if path.stat().st_size == 0:
        raise RuntimeError(f"Shard is empty: {path}")


def patch_shard(base_shard: Path, conf_shards, out_shard: Path, row_ids):
    validate_shard(base_shard)
    row_ids_tensor = torch.tensor(row_ids, dtype=torch.long)

    with safe_open(base_shard, framework="pt", device="cpu") as base_f:
        metadata = base_f.metadata()
        base_keys = list(base_f.keys())
        tensors = {name: base_f.get_tensor(name) for name in base_keys}

    for name, conf_shard in conf_shards.items():
        validate_shard(conf_shard)
        with safe_open(conf_shard, framework="pt", device="cpu") as conf_f:
            conf_t = conf_f.get_tensor(name)
            base_t = tensors[name]
            if conf_t.shape != base_t.shape:
                raise ValueError(f"Shape mismatch for {name}: {conf_t.shape} vs {base_t.shape}")
            if row_ids_tensor.max().item() >= base_t.size(0):
                raise ValueError(f"Row id out of range for {name}: max={row_ids_tensor.max().item()}")
            patched = base_t.clone()
            patched.index_copy_(0, row_ids_tensor, conf_t.index_select(0, row_ids_tensor))
            tensors[name] = patched

    save_file(tensors, str(out_shard), metadata=metadata)


def copy_dir(src: Path, dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.is_dir():
            continue
        shutil.copy2(item, dst / item.name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--confdet_dir", required=True, type=Path)
    parser.add_argument("--base_dir", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--force", action="store_true", help="overwrite out_dir if exists")
    args = parser.parse_args()

    confdet_dir = args.confdet_dir.resolve()
    base_dir = args.base_dir.resolve()
    out_dir = args.out_dir.resolve()
    for source in (base_dir, confdet_dir):
        if out_dir == source or source in out_dir.parents or out_dir in source.parents:
            raise ValueError("out_dir must be separate from both source checkpoint trees.")

    if out_dir.exists() and any(out_dir.iterdir()):
        if not args.force:
            raise RuntimeError(f"out_dir is not empty: {out_dir}")
        shutil.rmtree(out_dir)

    conf_map = load_token_map(confdet_dir / "tokenizer_config.json")
    base_map = load_token_map(base_dir / "tokenizer_config.json")
    score_ids = ensure_same_mapping(conf_map, base_map)

    base_index = load_index(base_dir / "model.safetensors.index.json")
    conf_index = load_index(confdet_dir / "model.safetensors.index.json")

    embed_name = find_tensor_name(base_index, EMBED_CANDIDATES)
    lm_head_name = find_tensor_name(base_index, LM_HEAD_CANDIDATES)
    if embed_name is None or lm_head_name is None:
        raise ValueError("Cannot find embed or lm_head tensor name in base checkpoint index")

    for name in (embed_name, lm_head_name):
        if name not in conf_index:
            raise ValueError(f"Tensor missing in confdet index: {name}")

    copy_dir(base_dir, out_dir)

    shards_to_patch = {}
    for name in (embed_name, lm_head_name):
        shards_to_patch.setdefault(base_index[name], {})[name] = confdet_dir / conf_index[name]
    for shard_name, conf_shards in shards_to_patch.items():
        out_shard = out_dir / shard_name
        patch_shard(base_dir / shard_name, conf_shards, out_shard, score_ids)

    print(f"patched checkpoint saved to: {out_dir}")


if __name__ == "__main__":
    main()
