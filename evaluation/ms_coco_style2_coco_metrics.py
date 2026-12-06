import argparse
import json
import os
import tempfile
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np


COCO_IOU_THRESHOLDS = [round(x, 2) for x in np.arange(0.5, 0.96, 0.05)]
COCO_AP75_INDEX = COCO_IOU_THRESHOLDS.index(0.75)
COCO_MAX_DETS_PER_IMAGE = 100

COCO_AREA_RANGES = {
    "all": (0.0, float("inf")),
    "small": (0.0, 32.0 * 32.0),
    "medium": (32.0 * 32.0, 96.0 * 96.0),
    "large": (96.0 * 96.0, float("inf")),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "COCO-style evaluation with mAP/AP50/AP75/AP_s/AP_m/AP_l/AR. "
            "Input/output arguments and conversion logic follow the target-format evaluator."
        )
    )
    parser.add_argument(
        "--pred_jsonl",
        type=str,
        required=True,
        help="Prediction JSONL path (contains extracted_predictions).",
    )
    parser.add_argument(
        "--gt_jsonl",
        type=str,
        required=True,
        help="GT JSONL path in target COCO annotation format.",
    )
    parser.add_argument(
        "--pred_tsv",
        type=str,
        default="",
        help="Optional output TSV path. If empty, use a temporary file.",
    )
    parser.add_argument(
        "--positive_only",
        type=lambda x: str2bool(x),
        nargs="?",
        const=True,
        default=False,
        help="Keep only categories that are GT-positive for each image.",
    )
    parser.add_argument(
        "--use_score",
        type=lambda x: str2bool(x),
        nargs="?",
        const=True,
        default=True,
        help="Use prediction score as confidence when true; otherwise use fixed default_conf.",
    )
    parser.add_argument(
        "--default_conf",
        type=float,
        default=0.2,
        help="Default confidence used when --use_score=false or score is missing.",
    )
    parser.add_argument(
        "--score_norm",
        type=float,
        default=100.0,
        help="Divide all scores by this factor: 100 for score tokens, 1 for probabilities.",
    )
    parser.add_argument(
        "--max_dets", type=int, default=COCO_MAX_DETS_PER_IMAGE,
        help="Maximum detections per image/category (COCO default: 100).",
    )
    parser.add_argument(
        "--eval_type",
        type=str,
        default="auto",
        choices=["auto", "coco", "lvis"],
        help="Evaluation type label.",
    )
    parser.add_argument(
        "--save_json",
        type=str,
        default="",
        help="Optional path to save metric summary JSON.",
    )
    parser.add_argument(
        "--keep_tmp_tsv",
        action="store_true",
        help="Keep temporary TSV file when --pred_tsv is not provided.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="script",
        choices=["script", "module", "auto"],
        help="Accepted for CLI compatibility. Ignored here.",
    )
    return parser.parse_args()


def str2bool(v) -> bool:
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in {"1", "true", "t", "yes", "y"}:
        return True
    if s in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {v}")


def detect_eval_type(instances_json: str, pred_tsv: str, eval_type: str) -> str:
    if eval_type != "auto":
        return eval_type
    gt_lower = instances_json.lower()
    pred_lower = pred_tsv.lower()
    if "lvis" in gt_lower or "lvis" in pred_lower:
        return "lvis"
    return "coco"


def normalize_category_name(name: str) -> str:
    return str(name).strip().lower().replace("_", " ")


def parse_bbox_from_item(item) -> Optional[Tuple[float, float, float, float]]:
    if isinstance(item, dict):
        bbox = item.get("bbox")
    else:
        bbox = item

    if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
        return None

    try:
        x1, y1, x2, y2 = [float(bbox[i]) for i in range(4)]
    except Exception:
        return None

    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def parse_confidence(item, use_score: bool, default_conf: float, score_norm: float):
    if not use_score:
        return float(default_conf), False

    score = None
    if isinstance(item, dict):
        score = item.get("score")
    if score is None:
        return float(default_conf), True

    try:
        val = float(score)
    except Exception:
        return float(default_conf), True

    if not np.isfinite(val):
        return float(default_conf), True
    if score_norm <= 0:
        raise ValueError("score_norm must be positive.")
    val = val / score_norm
    val = max(0.0, min(1.0, val))
    return float(val), False


def build_instances_from_gt_jsonl(gt_jsonl: str):
    if not os.path.exists(gt_jsonl):
        raise FileNotFoundError(f"gt jsonl not found: {gt_jsonl}")
    if os.path.getsize(gt_jsonl) == 0:
        raise ValueError(f"gt jsonl is empty: {gt_jsonl}")

    gt_by_image: Dict[str, Dict[str, List[List[float]]]] = defaultdict(lambda: defaultdict(list))
    image_hw: Dict[str, Tuple[int, int]] = {}
    cat_set = set()

    with open(gt_jsonl, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {gt_jsonl}:{line_idx}") from exc

            image_path = obj.get("image_path") or obj.get("image_name")
            if not image_path:
                continue
            image_path = str(image_path)
            gt = obj.get("gt", {}) or {}

            for cls_name, boxes in gt.items():
                cls = normalize_category_name(cls_name)
                if not isinstance(boxes, list):
                    continue
                for box in boxes:
                    parsed = parse_bbox_from_item(box)
                    if parsed is None:
                        continue
                    x1, y1, x2, y2 = parsed
                    gt_by_image[image_path][cls].append([x1, y1, x2, y2])
                    cat_set.add(cls)

                    width, height = image_hw.get(image_path, (1, 1))
                    width = int(max(width, np.ceil(max(1.0, x2))))
                    height = int(max(height, np.ceil(max(1.0, y2))))
                    image_hw[image_path] = (width, height)

            if image_path not in image_hw:
                image_hw[image_path] = (1, 1)
            gt_by_image.setdefault(image_path, defaultdict(list))

    categories = sorted(cat_set)
    cat_to_id = {cat: idx + 1 for idx, cat in enumerate(categories)}
    id_to_name = {idx + 1: cat for idx, cat in enumerate(categories)}

    image_paths = sorted(gt_by_image.keys())
    image_to_id = {path: idx + 1 for idx, path in enumerate(image_paths)}

    images = []
    annotations = []
    image_id_to_cat_ids: Dict[int, set] = defaultdict(set)
    ann_id = 1
    for image_path in image_paths:
        image_id = image_to_id[image_path]
        width, height = image_hw.get(image_path, (1, 1))
        images.append(
            {"id": image_id, "file_name": image_path, "width": int(width), "height": int(height)}
        )

        for cls_name, boxes in gt_by_image[image_path].items():
            cat_id = cat_to_id[cls_name]
            image_id_to_cat_ids[image_id].add(cat_id)
            for box in boxes:
                x1, y1, x2, y2 = box
                bw = x2 - x1
                bh = y2 - y1
                annotations.append(
                    {
                        "id": ann_id,
                        "image_id": image_id,
                        "category_id": cat_id,
                        "bbox": [x1, y1, bw, bh],
                        "area": float(bw * bh),
                        "iscrowd": 0,
                    }
                )
                ann_id += 1

    instances = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": cid, "name": id_to_name[cid]} for cid in sorted(id_to_name.keys())],
        "info": {},
        "licenses": [],
    }

    image_path_to_id = dict(image_to_id)
    basename_ids = defaultdict(list)
    for image_path, image_id in image_to_id.items():
        basename_ids[os.path.basename(image_path)].append(image_id)
    for basename, ids in basename_ids.items():
        if len(ids) == 1:
            image_path_to_id.setdefault(basename, ids[0])

    return {
        "instances": instances,
        "name_to_id": cat_to_id,
        "id_to_name": id_to_name,
        "image_path_to_id": image_path_to_id,
        "image_id_to_cat_ids": image_id_to_cat_ids,
    }


def convert_pred_jsonl_to_fasteval_tsv(
    pred_jsonl: str,
    gt_meta: Dict,
    out_tsv: str,
    positive_only: bool,
    use_score: bool,
    default_conf: float,
    score_norm: float,
) -> Dict[str, int]:
    name_to_id = gt_meta["name_to_id"]
    id_to_name = gt_meta["id_to_name"]
    image_path_to_id = gt_meta["image_path_to_id"]
    image_id_to_cat_ids = gt_meta["image_id_to_cat_ids"]

    final_result: Dict[int, List[Dict]] = {}
    stats = {
        "lines_total": 0,
        "lines_valid": 0,
        "images_missed_in_instances": 0,
        "pred_boxes_total": 0,
        "pred_boxes_kept": 0,
        "pred_boxes_invalid": 0,
        "pred_boxes_unknown_cat": 0,
        "pred_boxes_filtered_positive_only": 0,
        "pred_boxes_missing_score": 0,
    }

    with open(pred_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            stats["lines_total"] += 1
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue

            image_path = data.get("image_path") or data.get("image_name")
            if not image_path:
                continue
            image_path = str(image_path)
            image_id = image_path_to_id.get(image_path)
            if image_id is None:
                image_id = image_path_to_id.get(os.path.basename(image_path))
            if image_id is None:
                stats["images_missed_in_instances"] += 1
                continue

            extracted = data.get("extracted_predictions", {}) or {}
            entries: List[Dict] = []
            stats["lines_valid"] += 1

            for cate_name, items in extracted.items():
                cate_key = normalize_category_name(cate_name)
                cat_id = name_to_id.get(cate_key)
                if cat_id is None:
                    if isinstance(items, list):
                        stats["pred_boxes_unknown_cat"] += len(items)
                    continue

                if not isinstance(items, list):
                    continue

                for item in items:
                    stats["pred_boxes_total"] += 1
                    parsed = parse_bbox_from_item(item)
                    if parsed is None:
                        stats["pred_boxes_invalid"] += 1
                        continue

                    if positive_only and cat_id not in image_id_to_cat_ids.get(image_id, set()):
                        stats["pred_boxes_filtered_positive_only"] += 1
                        continue

                    x1, y1, x2, y2 = parsed
                    width = x2 - x1
                    height = y2 - y1
                    conf, used_default_due_to_missing = parse_confidence(
                        item=item,
                        use_score=use_score,
                        default_conf=default_conf,
                        score_norm=score_norm,
                    )
                    if used_default_due_to_missing:
                        stats["pred_boxes_missing_score"] += 1
                    entries.append(
                        {
                            "class": id_to_name[cat_id],
                            "conf": conf,
                            "rect": [x1, y1, width, height],
                        }
                    )
                    stats["pred_boxes_kept"] += 1

            if image_id in final_result:
                raise ValueError(f"Duplicate prediction record for image: {image_path}")
            final_result[image_id] = entries

    out_dir = os.path.dirname(out_tsv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(out_tsv, "w", encoding="utf-8") as f:
        for image_id, results in final_result.items():
            f.write(f"{image_id}\t{json.dumps(results, ensure_ascii=False)}\n")

    stats["images_in_tsv"] = len(final_result)
    return stats


def evaluate_coco_style_metrics(
    instances: Dict,
    pred_tsv: str,
    eval_type: str,
    max_dets: int = COCO_MAX_DETS_PER_IMAGE,
) -> Tuple[Dict[str, float], Dict]:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    if max_dets < 10:
        raise ValueError("max_dets must be at least 10.")
    gt = COCO()
    gt.dataset = instances
    gt.createIndex()
    category_ids = {normalize_category_name(cat["name"]): cat["id"]
                    for cat in instances["categories"]}
    detections = []
    with open(pred_tsv, "r", encoding="utf-8") as handle:
        for line in handle:
            image_id, entries = line.rstrip("\n").split("\t", 1)
            for entry in json.loads(entries):
                detections.append({
                    "image_id": int(image_id),
                    "category_id": category_ids[normalize_category_name(entry["class"])],
                    "bbox": entry["rect"],
                    "score": entry["conf"],
                })
    if detections:
        dt = gt.loadRes(detections)
    else:
        dt = COCO()
        dt.dataset = {"images": instances["images"], "categories": instances["categories"],
                      "annotations": []}
        dt.createIndex()
    evaluator = COCOeval(gt, dt, "bbox")
    evaluator.params.maxDets = [1, 10, max_dets]
    evaluator.evaluate()
    evaluator.accumulate()
    precision = evaluator.eval["precision"]
    recall = evaluator.eval["recall"]

    def mean_valid(values):
        valid = values[values > -1]
        return float(valid.mean()) if valid.size else -1.0

    metrics = {
        "eval_type": eval_type,
        "mAP": mean_valid(precision[:, :, :, 0, -1]),
        "AP50": mean_valid(precision[0, :, :, 0, -1]),
        "AP75": mean_valid(precision[COCO_AP75_INDEX, :, :, 0, -1]),
        "AP_s": mean_valid(precision[:, :, :, 1, -1]),
        "AP_m": mean_valid(precision[:, :, :, 2, -1]),
        "AP_l": mean_valid(precision[:, :, :, 3, -1]),
        "AR": mean_valid(recall[:, :, 0, -1]),
    }
    raw = {
        "backend": "pycocotools.COCOeval",
        "protocol": "COCO bbox (including datasets labeled lvis; not official LVIS AP)",
        "max_dets_per_image_category": max_dets,
        "iou_thresholds": evaluator.params.iouThrs.tolist(),
        "area_ranges": dict(zip(evaluator.params.areaRngLbl, evaluator.params.areaRng)),
        "annotation_note": "Target-format boxes do not carry crowd, ignore, or LVIS negative-category metadata.",
    }
    return metrics, raw


def print_metrics(metrics: Dict[str, float]) -> None:
    print("========== COCO-style Metrics ==========")
    print(f"Eval Type: {metrics['eval_type']}")
    print(f"mAP:  {metrics['mAP']:.4f}")
    print(f"AP50: {metrics['AP50']:.4f}")
    print(f"AP75: {metrics['AP75']:.4f}")
    print(f"AP_s: {metrics['AP_s']:.4f}")
    print(f"AP_m: {metrics['AP_m']:.4f}")
    print(f"AP_l: {metrics['AP_l']:.4f}")
    print(f"AR:   {metrics['AR']:.4f}")
    print("========================================")


def main() -> None:
    args = parse_args()
    tmp_path = ""
    pred_tsv = args.pred_tsv
    if not pred_tsv:
        fd, tmp_path = tempfile.mkstemp(prefix="confdet_", suffix=".tsv")
        os.close(fd)
        pred_tsv = tmp_path
    try:
        gt_meta = build_instances_from_gt_jsonl(args.gt_jsonl)
        convert_stats = convert_pred_jsonl_to_fasteval_tsv(
            args.pred_jsonl, gt_meta, pred_tsv, args.positive_only,
            args.use_score, args.default_conf, args.score_norm,
        )
        print(json.dumps(convert_stats, indent=2))
        if convert_stats.get("images_in_tsv", 0) == 0:
            raise ValueError("No prediction images match the GT dataset/split.")
        eval_type = detect_eval_type(args.gt_jsonl, args.pred_jsonl, args.eval_type)
        metrics, raw = evaluate_coco_style_metrics(
            gt_meta["instances"], pred_tsv, eval_type, max_dets=args.max_dets,
        )
        print_metrics(metrics)
        if args.save_json:
            os.makedirs(os.path.dirname(args.save_json) or ".", exist_ok=True)
            with open(args.save_json, "w", encoding="utf-8") as handle:
                json.dump({
                    "metrics": metrics,
                    "convert_stats": convert_stats,
                    "use_score": args.use_score,
                    "default_conf": args.default_conf,
                    "score_norm": args.score_norm,
                    "evaluation_protocol": raw,
                }, handle, ensure_ascii=False, indent=2)
            print(f"Saved JSON to: {args.save_json}")
    finally:
        if tmp_path and not args.keep_tmp_tsv:
            os.remove(tmp_path)


if __name__ == "__main__":
    main()
