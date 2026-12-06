#!/usr/bin/env python


import argparse
import json
from collections import defaultdict
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Merge GT and pseudo boxes with pseudo preferred. "
            "If a GT box matches a pseudo box, keep pseudo and drop GT."
        )
    )
    parser.add_argument("--gt_tsv", required=True, type=str, help="GT TSV")
    parser.add_argument("--pseudo_tsv", required=True, type=str, help="Pseudo TSV")
    parser.add_argument("--output_tsv", required=True, type=str, help="Output TSV")
    parser.add_argument(
        "--output_lineidx",
        type=str,
        default=None,
        help="Optional lineidx output (default: output_tsv + .lineidx)",
    )
    parser.add_argument("--iou_thr", type=float, default=0.5, help="IoU threshold")
    parser.add_argument(
        "--ignore_phrase",
        action="store_true",
        help="Match by IoU only, ignore phrase label",
    )
    parser.add_argument(
        "--drop_gt_if_overlap",
        action="store_true",
        help="Drop GT if it overlaps any pseudo (many-to-one). Default is one-to-one.",
    )
    return parser.parse_args()


def normalize_label(label: str) -> str:
    return str(label).strip().lower()


def normalize_box(box):
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None, False
    x0, y0, x1, y1 = box
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return [float(x0), float(y0), float(x1), float(y1)], True


def iou_xyxy(b1, b2):
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    denom = a1 + a2 - inter
    if denom <= 0:
        return 0.0
    return inter / denom


def load_pseudo_map(pseudo_tsv: Path):
    pseudo_map = {}
    order = []
    total_lines = 0
    invalid_lines = 0
    with pseudo_tsv.open("r", encoding="utf-8") as f:
        for line in f:
            total_lines += 1
            line = line.rstrip("\n")
            if not line or "\t" not in line:
                invalid_lines += 1
                continue
            img_id, payload = line.split("\t", 1)
            try:
                data = json.loads(payload)
            except Exception:
                invalid_lines += 1
                continue
            key = str(img_id)
            pseudo_map[key] = data
            order.append(key)
    return pseudo_map, order, total_lines, invalid_lines


def build_items(boxes, ignore_phrase):
    items = []
    if not isinstance(boxes, list):
        return items
    for idx, box in enumerate(boxes):
        if not isinstance(box, dict):
            continue
        bbox, ok = normalize_box(box.get("bbox"))
        if not ok:
            continue
        phrase = box.get("phrase", box.get("caption", ""))
        key = "__all__" if ignore_phrase else normalize_label(phrase)
        items.append({"idx": idx, "box": box, "bbox": bbox, "key": key})
    return items


def match_and_filter(
    gt_boxes, pseudo_boxes, iou_thr, ignore_phrase, drop_gt_if_overlap
):
    gt_items = build_items(gt_boxes, ignore_phrase)
    pseudo_items = build_items(pseudo_boxes, ignore_phrase)

    if not gt_items:
        return [], 0, 0

    if not pseudo_items:
        keep_gt = list(range(len(gt_boxes)))
        return keep_gt, 0, len(keep_gt)

    gt_by_key = defaultdict(list)
    pseudo_by_key = defaultdict(list)
    for item in gt_items:
        gt_by_key[item["key"]].append(item)
    for item in pseudo_items:
        pseudo_by_key[item["key"]].append(item)

    matched_gt = set()

    if drop_gt_if_overlap:
        for key, gts in gt_by_key.items():
            pseudos = pseudo_by_key.get(key, [])
            if not pseudos:
                continue
            for gt in gts:
                for pseudo in pseudos:
                    if iou_xyxy(gt["bbox"], pseudo["bbox"]) >= iou_thr:
                        matched_gt.add(gt["idx"])
                        break
        keep_gt = [i for i in range(len(gt_boxes)) if i not in matched_gt]
        return keep_gt, len(matched_gt), len(keep_gt)


    candidates = []
    for key, gts in gt_by_key.items():
        pseudos = pseudo_by_key.get(key, [])
        if not pseudos:
            continue
        for gt in gts:
            for pi, pseudo in enumerate(pseudos):
                iou = iou_xyxy(gt["bbox"], pseudo["bbox"])
                if iou >= iou_thr:
                    candidates.append((iou, gt["idx"], key, pi))
    candidates.sort(reverse=True, key=lambda x: x[0])

    used_pseudo = defaultdict(set)
    for iou, gt_idx, key, pseudo_idx in candidates:
        if gt_idx in matched_gt:
            continue
        if pseudo_idx in used_pseudo[key]:
            continue
        matched_gt.add(gt_idx)
        used_pseudo[key].add(pseudo_idx)

    keep_gt = [i for i in range(len(gt_boxes)) if i not in matched_gt]
    return keep_gt, len(matched_gt), len(keep_gt)


def merge_meta(gt_data, pseudo_data):
    merged = {}
    if gt_data:
        merged.update(gt_data)
    if pseudo_data:
        for k, v in pseudo_data.items():
            if k == "boxes":
                continue
            merged[k] = v
    return merged


def main():
    args = parse_args()
    gt_tsv = Path(args.gt_tsv)
    pseudo_tsv = Path(args.pseudo_tsv)
    output_tsv = Path(args.output_tsv)
    output_tsv.parent.mkdir(parents=True, exist_ok=True)
    lineidx_path = (
        Path(args.output_lineidx)
        if args.output_lineidx
        else Path(str(output_tsv) + ".lineidx")
    )

    pseudo_map, pseudo_order, pseudo_total, pseudo_invalid = load_pseudo_map(
        pseudo_tsv
    )

    total_lines = 0
    parsed_lines = 0
    invalid_lines = 0
    matched_gt = 0
    kept_gt = 0
    kept_pseudo = 0
    offset = 0

    used_ids = set()

    with gt_tsv.open("r", encoding="utf-8") as fin, output_tsv.open(
        "w", encoding="utf-8"
    ) as fout, lineidx_path.open("w", encoding="utf-8") as fidx:
        for line in fin:
            total_lines += 1
            line = line.rstrip("\n")
            if not line or "\t" not in line:
                invalid_lines += 1
                out_line = line + "\n"
                fout.write(out_line)
                fidx.write(str(offset) + "\n")
                offset += len(out_line.encode("utf-8"))
                continue

            img_id, payload = line.split("\t", 1)
            img_key = str(img_id)
            used_ids.add(img_key)

            try:
                gt_data = json.loads(payload)
            except Exception:
                invalid_lines += 1
                out_line = line + "\n"
                fout.write(out_line)
                fidx.write(str(offset) + "\n")
                offset += len(out_line.encode("utf-8"))
                continue

            pseudo_data = pseudo_map.get(img_key, None)
            gt_boxes = gt_data.get("boxes", [])
            pseudo_boxes = pseudo_data.get("boxes", []) if pseudo_data else []

            keep_gt_idx, matched, kept = match_and_filter(
                gt_boxes,
                pseudo_boxes,
                args.iou_thr,
                args.ignore_phrase,
                args.drop_gt_if_overlap,
            )
            matched_gt += matched
            kept_gt += kept
            kept_pseudo += len(pseudo_boxes) if isinstance(pseudo_boxes, list) else 0

            merged = merge_meta(gt_data, pseudo_data)
            merged_boxes = []
            if isinstance(pseudo_boxes, list):
                merged_boxes.extend(pseudo_boxes)
            if isinstance(gt_boxes, list):
                for idx in keep_gt_idx:
                    if 0 <= idx < len(gt_boxes):
                        merged_boxes.append(gt_boxes[idx])
            merged["boxes"] = merged_boxes

            out_line = f"{img_id}\t{json.dumps(merged, ensure_ascii=True)}\n"
            fout.write(out_line)
            fidx.write(str(offset) + "\n")
            offset += len(out_line.encode("utf-8"))
            parsed_lines += 1


        for img_key in pseudo_order:
            if img_key in used_ids:
                continue
            pseudo_data = pseudo_map.get(img_key, None)
            if pseudo_data is None:
                continue
            merged = merge_meta(None, pseudo_data)
            if "boxes" not in merged:
                merged["boxes"] = pseudo_data.get("boxes", [])
            out_line = f"{img_key}\t{json.dumps(merged, ensure_ascii=True)}\n"
            fout.write(out_line)
            fidx.write(str(offset) + "\n")
            offset += len(out_line.encode("utf-8"))
            parsed_lines += 1
            kept_pseudo += len(pseudo_data.get("boxes", []))

    print(
        "done.",
        f"gt_lines={total_lines}",
        f"parsed_lines={parsed_lines}",
        f"invalid_lines={invalid_lines}",
        f"matched_gt={matched_gt}",
        f"kept_gt={kept_gt}",
        f"kept_pseudo={kept_pseudo}",
    )
    print(
        "pseudo_stats:",
        f"total_lines={pseudo_total}",
        f"invalid_lines={pseudo_invalid}",
    )
    print(f"output_tsv={output_tsv}")
    print(f"lineidx={lineidx_path}")


if __name__ == "__main__":
    main()
