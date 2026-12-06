import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert box-eval JSONL records like COCO.jsonl / VisDrone.jsonl "
            "to the target training format with image_name and annotation.boxes."
        )
    )
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        nargs="+",
        required=True,
        help="One or more source JSONL files to merge and convert.",
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        required=True,
        help="Output JSONL path in target format.",
    )
    parser.add_argument(
        "--image-root-base",
        type=Path,
        default=None,
        help=(
            "Optional base directory prepended to each source image_path. "
            "If omitted, the script infers the grandparent directory of each input JSONL path."
        ),
    )
    parser.add_argument(
        "--skip-empty",
        action="store_true",
        help="Skip records that have no valid boxes after conversion.",
    )
    return parser.parse_args()


def normalize_input_paths(input_jsonl: Path | Sequence[Path]) -> List[Path]:
    if isinstance(input_jsonl, Path):
        return [input_jsonl]
    return [Path(path) for path in input_jsonl]


def infer_image_root_base(input_jsonl: Path) -> Path:
    try:
        return input_jsonl.parents[2]
    except IndexError as exc:
        raise ValueError(
            f"Cannot infer image root from input path: {input_jsonl}"
        ) from exc


def normalize_image_name(image_path: str, image_root_base: Path) -> str:
    return (image_root_base / Path(image_path)).resolve(strict=False).as_posix()


def build_label_order(categories: Sequence[str], gt: Dict[str, List[List[float]]]) -> List[str]:
    ordered_labels: List[str] = []
    seen = set()

    for label in categories:
        if label not in seen:
            ordered_labels.append(label)
            seen.add(label)

    for label in gt.keys():
        if label not in seen:
            ordered_labels.append(label)
            seen.add(label)

    return ordered_labels


def is_valid_box(box: Sequence[float]) -> bool:
    if len(box) != 4:
        return False
    x1, y1, x2, y2 = box
    return x2 > x1 and y2 > y1


def convert_record(record: Dict, image_root_base: Path) -> Tuple[Dict, int]:
    image_path = record.get("image_path")
    gt = record.get("gt")

    if not image_path or not isinstance(gt, dict):
        raise ValueError("Each source record must contain 'image_path' and dict 'gt'.")

    categories = record.get("categories") or []
    if not isinstance(categories, list):
        categories = []

    boxes: List[Dict] = []
    valid_box_count = 0
    for label in build_label_order(categories, gt):
        label_boxes = gt.get(label, [])
        if not isinstance(label_boxes, list):
            continue

        for box in label_boxes:
            if not isinstance(box, list) or not is_valid_box(box):
                continue
            boxes.append(
                {
                    "bbox": [float(coord) for coord in box],
                    "phrase": str(label),
                }
            )
            valid_box_count += 1

    converted = {
        "image_name": normalize_image_name(image_path, image_root_base),
        "annotation": {"boxes": boxes},
    }
    return converted, valid_box_count


def iter_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Failed to parse {path} line {line_no}: {exc}") from exc


def main() -> None:
    args = parse_args()
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    total_records = 0
    written_records = 0
    total_boxes = 0

    with args.output_jsonl.open("w", encoding="utf-8") as out_f:
        for input_path in normalize_input_paths(args.input_jsonl):
            image_root_base = args.image_root_base or infer_image_root_base(input_path)
            for record in iter_jsonl(input_path):
                total_records += 1
                converted, valid_box_count = convert_record(record, image_root_base)
                if args.skip_empty and valid_box_count == 0:
                    continue

                out_f.write(json.dumps(converted, ensure_ascii=False) + "\n")
                written_records += 1
                total_boxes += valid_box_count

    print(f"Converted {written_records}/{total_records} records.")
    print(f"Total valid boxes written: {total_boxes}")
    print(f"Saved target JSONL to: {args.output_jsonl}")


if __name__ == "__main__":
    main()
