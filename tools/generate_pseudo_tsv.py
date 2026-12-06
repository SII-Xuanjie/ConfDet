#!/usr/bin/env python


import argparse
import json
import random
import sys
from base64 import b64decode
from io import BytesIO
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def normalize_label(label: str) -> str:
    return label.strip().lower()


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
    return inter / (a1 + a2 - inter)


def load_image_from_tsv(img_handle, img_line_idx: int) -> Image.Image:
    img_handle.seek(img_line_idx)
    line = img_handle.readline()
    if not line:
        raise ValueError(f"Missing image line at offset {img_line_idx}")
    if isinstance(line, bytes):
        line = line.decode("utf-8")
    parts = line.rstrip("\n").split("\t", 1)
    if len(parts) != 2:
        raise ValueError(f"Invalid image tsv line at offset {img_line_idx}")
    img = parts[1]
    if img.startswith("b'") and img.endswith("'"):
        img = img[2:-1]
    img = BytesIO(b64decode(img))
    return Image.open(img).convert("RGB")


def build_gt(ann_dict):
    categories = []
    seen = set()
    gt_by_label = {}
    for box in ann_dict.get("boxes", []):
        phrase = box.get("phrase") or box.get("caption") or ""
        phrase = phrase.strip()
        if not phrase:
            continue
        if phrase not in seen:
            seen.add(phrase)
            categories.append(phrase)
        key = normalize_label(phrase)
        bbox = box.get("bbox", [])
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            gt_by_label.setdefault(key, []).append(bbox)
    return categories, gt_by_label


def flatten_predictions(extracted):
    preds = []
    if not isinstance(extracted, dict):
        return preds
    for phrase, items in extracted.items():
        if not phrase:
            continue
        phrase = str(phrase).strip()
        for item in items:
            bbox = None
            if isinstance(item, dict):
                if item.get("type") == "box":
                    bbox = item.get("coords")
                elif "bbox" in item:
                    bbox = item.get("bbox")
            elif isinstance(item, (list, tuple)) and len(item) == 4:
                bbox = item
            if not bbox or len(bbox) != 4:
                continue
            preds.append(
                {
                    "phrase": phrase,
                    "bbox": [float(v) for v in bbox],
                }
            )
    return preds


def assign_scores(preds, gt_by_label, iou_thr, score_norm, fp_score_max, rng):
    scored = []
    for pred in preds:
        phrase = pred["phrase"]
        key = normalize_label(phrase)
        gt_boxes = gt_by_label.get(key, [])
        best_iou = 0.0
        if gt_boxes:
            for gt_box in gt_boxes:
                if len(gt_box) != 4:
                    continue
                best_iou = max(best_iou, iou_xyxy(pred["bbox"], gt_box))
        if gt_boxes and best_iou >= iou_thr:
            score = int(round(best_iou * score_norm))
            score = max(0, min(int(score_norm), score))
        else:
            score = rng.randint(0, fp_score_max)
        scored.append(
            {
                "bbox": pred["bbox"],
                "phrase": phrase,
                "score": score,
            }
        )
    return scored


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--backend", type=str, default="transformers")
    parser.add_argument("--img_tsv", type=str, required=True)
    parser.add_argument("--ann_tsv", type=str, required=True)
    parser.add_argument(
        "--out_tsv", type=str, required=True
    )
    parser.add_argument("--iou_thr", type=float, default=0.5)
    parser.add_argument("--score_norm", type=float, default=100.0)
    parser.add_argument("--fp_score_max", type=int, default=50)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--end_idx", type=int, default=-1)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--min_pixels", type=int, default=16 * 28 * 28)
    parser.add_argument("--max_pixels", type=int, default=2560 * 28 * 28)
    parser.add_argument(
        "--torch_dtype",
        type=str,
        default="auto",
        choices=["auto", "float32", "float16", "bfloat16"],
    )
    parser.add_argument("--attn_implementation", type=str, default=None)
    parser.add_argument("--log_every", type=int, default=50)
    return parser.parse_args()


def main():
    args = parse_args()
    from confdet_model import ConfDetWrapper
    img_tsv = Path(args.img_tsv)
    ann_tsv = Path(args.ann_tsv)
    out_tsv = Path(args.out_tsv)
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    lineidx_path = Path(str(out_tsv) + ".lineidx")

    if args.torch_dtype == "auto":
        torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    else:
        torch_dtype = getattr(torch, args.torch_dtype)

    if args.attn_implementation:
        attn_impl = args.attn_implementation
    else:
        attn_impl = "flash_attention_2" if torch.cuda.is_available() else "eager"

    wrapper_kwargs = dict(
        model_path=args.model_path,
        backend=args.backend,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        max_tokens=args.max_tokens,
    )
    if args.backend.lower() == "transformers":
        wrapper_kwargs["torch_dtype"] = torch_dtype
        wrapper_kwargs["attn_implementation"] = attn_impl

    model = ConfDetWrapper(**wrapper_kwargs)

    rng = random.Random(args.seed) if args.seed is not None else random

    total = 0
    written = 0
    offset = 0
    with open(img_tsv, "rb") as img_handle, open(
        ann_tsv, "r", encoding="utf-8"
    ) as ann_handle, open(out_tsv, "w", encoding="utf-8") as out_handle, open(
        lineidx_path, "w", encoding="utf-8"
    ) as lineidx_handle:
        for idx, line in enumerate(ann_handle):
            if idx < args.start_idx:
                continue
            if args.end_idx >= 0 and idx >= args.end_idx:
                break
            total += 1
            line = line.rstrip("\n")
            if not line:
                continue
            try:
                img_line_idx_str, ann_json = line.split("\t", 1)
                img_line_idx = int(img_line_idx_str)
                ann_dict = json.loads(ann_json)
            except Exception as exc:
                print(f"[warn] skip bad annotation line {idx}: {exc}")
                continue

            categories, gt_by_label = build_gt(ann_dict)
            if not categories:
                categories = ["object"]

            size = None
            if "height" in ann_dict and "width" in ann_dict:
                try:
                    size = [int(ann_dict["height"]), int(ann_dict["width"])]
                except Exception:
                    size = None

            preds_scored = []
            try:
                image = load_image_from_tsv(img_handle, img_line_idx)
                if size is None:
                    size = [int(image.height), int(image.width)]
                result = model.inference(
                    images=image,
                    task="detection",
                    categories=categories,
                )
                extracted = result[0].get("extracted_predictions", {}) if result else {}
                preds = flatten_predictions(extracted)
                preds_scored = assign_scores(
                    preds,
                    gt_by_label,
                    args.iou_thr,
                    args.score_norm,
                    args.fp_score_max,
                    rng,
                )
            except Exception as exc:
                print(f"[warn] inference failed at line {idx}: {exc}")
                preds_scored = []

            out_obj = {"boxes": preds_scored, "size": size or []}
            out_line = f"{img_line_idx}\t{json.dumps(out_obj, ensure_ascii=True)}\n"
            out_handle.write(out_line)
            lineidx_handle.write(str(offset) + "\n")
            offset += len(out_line.encode("utf-8"))
            written += 1
            if args.log_every > 0 and written % args.log_every == 0:
                print(f"[info] wrote {written} lines")

    print(f"done. processed={total} written={written}")
    print(f"output tsv: {out_tsv}")
    print(f"lineidx: {lineidx_path}")


if __name__ == "__main__":
    main()
