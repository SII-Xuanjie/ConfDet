#!/usr/bin/env python


import argparse
import json
import random
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Assign confidence scores to GT boxes using pseudo labels when matched; "
            "otherwise assign a low random score."
        )
    )
    parser.add_argument("--gt_tsv", required=True, type=str, help="GT annotations TSV")
    parser.add_argument(
        "--pseudo_tsv", required=True, type=str, help="Pseudo annotations TSV"
    )
    parser.add_argument("--output_tsv", required=True, type=str, help="Output TSV")
    parser.add_argument(
        "--output_lineidx",
        type=str,
        default=None,
        help="Optional lineidx output (default: output_tsv + .lineidx)",
    )
    parser.add_argument("--iou_thr", type=float, default=0.5, help="IoU threshold")
    parser.add_argument("--min_score", type=float, default=20.0)
    parser.add_argument("--max_score", type=float, default=50.0)
    parser.add_argument(
        "--low_score_precision",
        type=int,
        default=0,
        help="Decimal places for low random scores (0 = integer)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--allow_reuse",
        action="store_true",
        help="Allow a pseudo box to match multiple GT boxes",
    )
    parser.add_argument(
        "--ignore_phrase",
        action="store_true",
        help="Match by IoU only, ignore phrase label",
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


def sample_low_score(rng, min_score, max_score, precision):
    if precision <= 0:
        return int(rng.randint(int(min_score), int(max_score)))
    value = rng.uniform(min_score, max_score)
    return round(value, precision)


def load_pseudo_map(pseudo_tsv: Path, ignore_phrase: bool):
    pseudo_map = {}
    total_boxes = 0
    skipped_boxes = 0
    invalid_lines = 0
    with pseudo_tsv.open("r", encoding="utf-8") as f:
        for line in f:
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
            boxes = data.get("boxes", [])
            if not isinstance(boxes, list):
                invalid_lines += 1
                continue
            img_key = str(img_id)
            entry = pseudo_map.setdefault(img_key, {})
            for box in boxes:
                if not isinstance(box, dict):
                    skipped_boxes += 1
                    continue
                bbox, ok = normalize_box(box.get("bbox"))
                if not ok:
                    skipped_boxes += 1
                    continue
                score = box.get("score", None)
                if score is None:
                    skipped_boxes += 1
                    continue
                try:
                    score = float(score)
                except (TypeError, ValueError):
                    skipped_boxes += 1
                    continue
                phrase = box.get("phrase", box.get("caption", ""))
                key = "__all__" if ignore_phrase else normalize_label(phrase)
                entry.setdefault(key, []).append({"bbox": bbox, "score": score})
                total_boxes += 1
    return pseudo_map, total_boxes, skipped_boxes, invalid_lines


def assign_scores_to_line(
    data,
    pseudo_entry,
    iou_thr,
    rng,
    min_score,
    max_score,
    precision,
    allow_reuse,
    ignore_phrase,
):
    boxes = data.get("boxes", [])
    if not isinstance(boxes, list) or not boxes:
        return data, 0, 0

    matched = 0
    unmatched = 0


    gt_by_label = {}
    for idx, box in enumerate(boxes):
        if not isinstance(box, dict):
            continue
        phrase = box.get("phrase", box.get("caption", ""))
        key = "__all__" if ignore_phrase else normalize_label(phrase)
        bbox, ok = normalize_box(box.get("bbox"))
        if not ok:
            gt_by_label.setdefault(key, []).append((idx, None))
        else:
            gt_by_label.setdefault(key, []).append((idx, bbox))


    assigned_scores = {}

    for label_key, gt_items in gt_by_label.items():
        pseudo_list = pseudo_entry.get(label_key, []) if pseudo_entry else []
        if not pseudo_list:
            for idx, _bbox in gt_items:
                assigned_scores[idx] = sample_low_score(
                    rng, min_score, max_score, precision
                )
                unmatched += 1
            continue

        if allow_reuse:
            for idx, gt_box in gt_items:
                if gt_box is None:
                    assigned_scores[idx] = sample_low_score(
                        rng, min_score, max_score, precision
                    )
                    unmatched += 1
                    continue
                best_iou = 0.0
                best_score = None
                for pseudo in pseudo_list:
                    iou = iou_xyxy(gt_box, pseudo["bbox"])
                    if iou > best_iou:
                        best_iou = iou
                        best_score = pseudo["score"]
                if best_iou >= iou_thr and best_score is not None:
                    assigned_scores[idx] = best_score
                    matched += 1
                else:
                    assigned_scores[idx] = sample_low_score(
                        rng, min_score, max_score, precision
                    )
                    unmatched += 1
            continue


        candidates = []
        for gi, gt_box in gt_items:
            if gt_box is None:
                continue
            for pi, pseudo in enumerate(pseudo_list):
                iou = iou_xyxy(gt_box, pseudo["bbox"])
                if iou >= iou_thr:
                    candidates.append((iou, gi, pi))
        candidates.sort(reverse=True, key=lambda x: x[0])

        matched_gt = set()
        used_pseudo = set()
        for iou, gi, pi in candidates:
            if gi in matched_gt or pi in used_pseudo:
                continue
            assigned_scores[gi] = pseudo_list[pi]["score"]
            matched_gt.add(gi)
            used_pseudo.add(pi)
            matched += 1

        for gi, gt_box in gt_items:
            if gi in assigned_scores:
                continue
            assigned_scores[gi] = sample_low_score(
                rng, min_score, max_score, precision
            )
            unmatched += 1


    for idx, box in enumerate(boxes):
        if not isinstance(box, dict):
            continue
        if idx in assigned_scores:
            box["score"] = assigned_scores[idx]

    data["boxes"] = boxes
    return data, matched, unmatched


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

    rng = random.Random(args.seed)

    pseudo_map, pseudo_boxes, pseudo_skipped, pseudo_invalid = load_pseudo_map(
        pseudo_tsv, args.ignore_phrase
    )

    total_lines = 0
    parsed_lines = 0
    matched_boxes = 0
    unmatched_boxes = 0
    invalid_lines = 0
    offset = 0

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
            try:
                data = json.loads(payload)
            except Exception:
                invalid_lines += 1
                out_line = line + "\n"
                fout.write(out_line)
                fidx.write(str(offset) + "\n")
                offset += len(out_line.encode("utf-8"))
                continue

            img_key = str(img_id)
            pseudo_entry = pseudo_map.get(img_key, {})

            if args.ignore_phrase:
                pseudo_entry = {"__all__": pseudo_entry.get("__all__", [])}

            data, matched, unmatched = assign_scores_to_line(
                data,
                pseudo_entry,
                args.iou_thr,
                rng,
                args.min_score,
                args.max_score,
                args.low_score_precision,
                args.allow_reuse,
                args.ignore_phrase,
            )
            matched_boxes += matched
            unmatched_boxes += unmatched

            out_line = f"{img_id}\t{json.dumps(data, ensure_ascii=True)}\n"
            fout.write(out_line)
            fidx.write(str(offset) + "\n")
            offset += len(out_line.encode("utf-8"))
            parsed_lines += 1

    print(
        "done.",
        f"total_lines={total_lines}",
        f"parsed_lines={parsed_lines}",
        f"matched_boxes={matched_boxes}",
        f"unmatched_boxes={unmatched_boxes}",
        f"invalid_lines={invalid_lines}",
    )
    print(
        "pseudo_stats:",
        f"boxes={pseudo_boxes}",
        f"skipped={pseudo_skipped}",
        f"invalid_lines={pseudo_invalid}",
    )
    print(f"output_tsv={output_tsv}")
    print(f"lineidx={lineidx_path}")


if __name__ == "__main__":
    main()
