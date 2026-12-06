import argparse
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert target_format.jsonl records with image_name + annotation.boxes "
            "into the JSONL files required by inference_text_prompt_score.py and "
            "ms_coco_style2_coco_metrics.py."
        )
    )
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        required=True,
        help="Input target_format.jsonl path.",
    )
    parser.add_argument(
        "--eval-jsonl",
        type=Path,
        required=True,
        help="Output JSONL for inference_text_prompt_score.py.",
    )
    parser.add_argument(
        "--gt-jsonl",
        type=Path,
        required=True,
        help="Output GT JSONL for ms_coco_style2_coco_metrics.py.",
    )
    parser.add_argument(
        "--image-root-dir", type=Path, default=Path("."),
        help="Base directory for checking relative image paths.",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        required=True,
        help="dataset_name written into the generated JSONL files.",
    )
    parser.add_argument(
        "--task-name",
        type=str,
        default="common_object_detection",
        help="task_name written into the generated JSONL files.",
    )
    parser.add_argument(
        "--path-rewrite",
        nargs=2,
        action="append",
        metavar=("FROM", "TO"),
        default=[],
        help=(
            "Optional path prefix rewrite applied to image_name before writing "
            "image_path. Can be provided multiple times."
        ),
    )
    parser.add_argument(
        "--label-map-json",
        type=Path,
        default=None,
        help="Optional JSON file mapping raw labels to normalized labels.",
    )
    parser.add_argument(
        "--lowercase-labels",
        action="store_true",
        help="Lowercase labels after optional label mapping.",
    )
    parser.add_argument(
        "--categories-json", type=Path,
        help="JSON list of benchmark class names; otherwise use the dataset-wide label vocabulary.",
    )
    parser.add_argument(
        "--keep-empty",
        action="store_true",
        default=True,
        help="Keep negative images (the default).",
    )
    parser.add_argument(
        "--check-image-exists",
        action="store_true",
        help="Count missing image files after path rewriting.",
    )
    parser.add_argument(
        "--strict-images",
        action="store_true",
        help="Fail if any rewritten image path does not exist.",
    )
    parser.add_argument(
        "--strict-unique-basenames",
        action="store_true",
        help=(
            "Fail when two different image paths share the same basename. "
            "Exact image paths are used first; basename fallback requires uniqueness."
        ),
    )
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}") from exc


def load_label_map(path: Optional[Path]) -> Dict[str, str]:
    if path is None:
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"label_map_json must contain a JSON object: {path}")
    mapping: Dict[str, str] = {}
    for key, value in data.items():
        mapping[str(key).strip()] = str(value).strip()
    return mapping


def rewrite_path(path_str: str, rewrites: Sequence[Sequence[str]]) -> str:
    rewritten = str(path_str).strip()
    for src, dst in rewrites:
        if rewritten.startswith(src):
            rewritten = dst + rewritten[len(src) :]
            break
    return Path(rewritten).as_posix()


def normalize_label(label: str, label_map: Dict[str, str], lowercase: bool) -> str:
    raw = str(label).strip()
    mapped = label_map.get(raw, label_map.get(raw.lower(), raw))
    return mapped.lower() if lowercase else mapped


def parse_bbox(item: Dict) -> Optional[List[float]]:
    if not isinstance(item, dict):
        return None
    bbox = item.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
        return None
    try:
        x1, y1, x2, y2 = [float(bbox[i]) for i in range(4)]
    except Exception:
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def build_gt_and_categories(
    boxes: Sequence[Dict], label_map: Dict[str, str], lowercase: bool
) -> Tuple[Dict[str, List[List[float]]], List[str], int]:
    gt: Dict[str, List[List[float]]] = {}
    categories: List[str] = []
    invalid_boxes = 0

    for item in boxes:
        bbox = parse_bbox(item)
        if bbox is None:
            invalid_boxes += 1
            continue

        label = normalize_label(item.get("phrase", ""), label_map, lowercase)
        if not label:
            invalid_boxes += 1
            continue

        if label not in gt:
            gt[label] = []
            categories.append(label)
        gt[label].append(bbox)

    return gt, categories, invalid_boxes


def make_tmp_output_path(path: Path) -> Path:
    suffix = "".join(path.suffixes)
    stem = path.name[: -len(suffix)] if suffix else path.name
    tmp_name = f"{stem}.tmp{suffix}" if suffix else f"{path.name}.tmp"
    return path.with_name(tmp_name)


def ensure_parent(path: Path) -> None:
    if path.parent:
        path.parent.mkdir(parents=True, exist_ok=True)


def cleanup_file(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass


def main() -> None:
    args = parse_args()
    label_map = load_label_map(args.label_map_json)
    if args.categories_json:
        labels = json.loads(args.categories_json.read_text(encoding="utf-8"))
        if not isinstance(labels, list) or not all(isinstance(label, str) for label in labels):
            raise ValueError("categories-json must contain a list of class names.")
        prompt_categories = sorted({normalize_label(label, label_map, args.lowercase_labels)
                                    for label in labels if label.strip()})
    else:
        vocabulary = set()
        for record in iter_jsonl(args.input_jsonl):
            _, categories, _ = build_gt_and_categories(
                (record.get("annotation") or {}).get("boxes") or [], label_map, args.lowercase_labels,
            )
            vocabulary.update(categories)
        prompt_categories = sorted(vocabulary)
    if not prompt_categories:
        raise ValueError("No query categories found; provide --categories-json for an empty-GT dataset.")

    ensure_parent(args.eval_jsonl)
    ensure_parent(args.gt_jsonl)
    tmp_eval = make_tmp_output_path(args.eval_jsonl)
    tmp_gt = make_tmp_output_path(args.gt_jsonl)

    stats = {
        "records_total": 0,
        "records_written": 0,
        "records_skipped_empty": 0,
        "boxes_valid": 0,
        "boxes_invalid": 0,
        "images_checked": 0,
        "images_missing": 0,
    }
    category_set = set()
    basename_to_path: Dict[str, str] = {}
    basename_collisions: Dict[str, List[str]] = {}

    try:
        with tmp_eval.open("w", encoding="utf-8") as eval_f, tmp_gt.open(
            "w", encoding="utf-8"
        ) as gt_f:
            for record in iter_jsonl(args.input_jsonl):
                stats["records_total"] += 1

                raw_image_path = record.get("image_name") or record.get("image_path")
                if not raw_image_path:
                    raise ValueError(
                        f"Missing image_name/image_path in record #{stats['records_total']}"
                    )
                image_path = rewrite_path(str(raw_image_path), args.path_rewrite)

                basename = os.path.basename(image_path)
                if basename in basename_to_path and basename_to_path[basename] != image_path:
                    paths = sorted({basename_to_path[basename], image_path})
                    basename_collisions[basename] = paths
                    if args.strict_unique_basenames:
                        raise ValueError(
                            "Detected duplicated image basename mapped to different paths: "
                            f"{basename} -> {paths}. "
                            "The evaluator matches images by basename, so this dataset "
                            "must be disambiguated before evaluation."
                        )
                else:
                    basename_to_path[basename] = image_path

                if args.check_image_exists or args.strict_images:
                    stats["images_checked"] += 1
                    if not (args.image_root_dir / image_path).exists():
                        stats["images_missing"] += 1
                        if args.strict_images:
                            raise FileNotFoundError(
                                f"Image not found after path rewrite: {image_path}"
                            )

                annotation = record.get("annotation") or {}
                boxes = annotation.get("boxes") or []
                if not isinstance(boxes, list):
                    raise ValueError(
                        f"annotation.boxes must be a list in record #{stats['records_total']}"
                    )

                gt, categories, invalid_boxes = build_gt_and_categories(
                    boxes=boxes,
                    label_map=label_map,
                    lowercase=args.lowercase_labels,
                )
                valid_boxes = sum(len(v) for v in gt.values())
                missing_labels = set(categories) - set(prompt_categories)
                if missing_labels:
                    raise ValueError(f"Query vocabulary is missing GT labels: {sorted(missing_labels)}")

                stats["boxes_valid"] += valid_boxes
                stats["boxes_invalid"] += invalid_boxes
                category_set.update(categories)

                if not categories and not args.keep_empty:
                    stats["records_skipped_empty"] += 1
                    continue

                eval_record = {
                    "image_path": image_path,
                    "categories": prompt_categories,
                    "gt": gt,
                    "dataset_name": args.dataset_name,
                    "task_name": args.task_name,
                }
                gt_record = {
                    "image_path": image_path,
                    "gt": gt,
                    "dataset_name": args.dataset_name,
                    "task_name": args.task_name,
                }

                eval_f.write(json.dumps(eval_record, ensure_ascii=False) + "\n")
                gt_f.write(json.dumps(gt_record, ensure_ascii=False) + "\n")
                stats["records_written"] += 1

        tmp_eval.replace(args.eval_jsonl)
        tmp_gt.replace(args.gt_jsonl)
    except Exception:
        cleanup_file(tmp_eval)
        cleanup_file(tmp_gt)
        raise

    print("Done.")
    print(f"input_jsonl={args.input_jsonl}")
    print(f"eval_jsonl={args.eval_jsonl}")
    print(f"gt_jsonl={args.gt_jsonl}")
    print(f"dataset_name={args.dataset_name}")
    print(f"task_name={args.task_name}")
    print(f"unique_categories={len(category_set)}")
    for key in sorted(stats.keys()):
        print(f"{key}={stats[key]}")
    print(f"basename_collisions={len(basename_collisions)}")
    if basename_collisions:
        preview = list(sorted(basename_collisions.items()))[:5]
        for basename, paths in preview:
            print(f"collision_example={basename} -> {paths}")


if __name__ == "__main__":
    main()
