import argparse
import json
import os
import re

from tqdm import tqdm


def get_args():
    parser = argparse.ArgumentParser(description="Merge prediction results")
    parser.add_argument(
        "--root_path",
        type=str,
        required=True,
        help="path to coco json file",
    )
    parser.add_argument(
        "--dump_anno_path",
        type=str,
        required=True,
        help="path to coco image file",
    )
    args = parser.parse_args()
    return args


def extract_numbers(file_path):
    match = re.search(r"_(-?\d+)_(-?\d+)\.jsonl$", file_path)
    if match:
        return int(match.group(1)), int(match.group(2))
    return float("inf"), float("inf")


if __name__ == "__main__":
    args = get_args()
    root_path = args.root_path
    dump_anno_path = args.dump_anno_path
    files = os.listdir(root_path)
    tsv_files = [f for f in files if f.endswith(".jsonl")
                 and os.path.abspath(os.path.join(root_path, f)) != os.path.abspath(dump_anno_path)]

    json_files = sorted(tsv_files, key=extract_numbers)

    json_files = [os.path.join(root_path, f) for f in json_files]

    total_anno = []
    for json_file in tqdm(json_files):
        with open(json_file, "r", encoding="utf-8") as f:
            lines = [json.loads(line) for line in f if line.strip()]
        total_anno.extend(lines)
    os.makedirs(os.path.dirname(args.dump_anno_path) or ".", exist_ok=True)
    with open(args.dump_anno_path, "w", encoding="utf-8") as f:
        for anno in total_anno:
            f.write(json.dumps(anno, ensure_ascii=False) + "\n")
