import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.inference_grounding_dino import detect_with_grounding_dino, load_model_and_processor
from tools.generate_pseudo_tsv import build_gt, load_image_from_tsv


def flatten_teacher_predictions(predictions):
    return [{"bbox": item["bbox"], "phrase": phrase, "score": item["score"]}
            for phrase, items in predictions.items() for item in items]


def parse_args():
    parser = argparse.ArgumentParser(description="Generate Grounding DINO teacher confidence TSV.")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--img_tsv", type=Path, required=True)
    parser.add_argument("--ann_tsv", type=Path, required=True)
    parser.add_argument("--out_tsv", type=Path, required=True)
    parser.add_argument("--box_threshold", type=float, default=0.25)
    parser.add_argument("--text_threshold", type=float, default=0.25)
    parser.add_argument("--query_mode", choices=["multi_category", "per_category"], default="multi_category")
    parser.add_argument("--device_map", default="auto")
    parser.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    parser.add_argument("--attn_implementation", default="")
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--end_idx", type=int, default=-1)
    return parser.parse_args()


def main():
    args = parse_args()
    if not all(0.0 <= value <= 1.0 for value in (args.box_threshold, args.text_threshold)):
        raise ValueError("Teacher thresholds must be in [0, 1].")
    model, processor = load_model_and_processor(args)
    args.out_tsv.parent.mkdir(parents=True, exist_ok=True)
    lineidx = Path(str(args.out_tsv) + ".lineidx")
    offset = 0
    written = 0
    with args.img_tsv.open("rb") as images, args.ann_tsv.open(encoding="utf-8") as annotations, \
            args.out_tsv.open("w", encoding="utf-8") as output, lineidx.open("w", encoding="utf-8") as index:
        for row, line in enumerate(annotations):
            if row < args.start_idx:
                continue
            if args.end_idx >= 0 and row >= args.end_idx:
                break
            if not line.strip():
                continue
            image_offset, payload = line.rstrip("\n").split("\t", 1)
            annotation = json.loads(payload)
            categories, _ = build_gt(annotation)
            image = load_image_from_tsv(images, int(image_offset))
            queries = [[category] for category in categories] if args.query_mode == "per_category" else [categories]
            boxes = []
            for query in queries:
                if query:
                    predictions, _, _ = detect_with_grounding_dino(model, processor, image, query, args)
                    boxes.extend(flatten_teacher_predictions(predictions))
            result = {"boxes": boxes, "size": [image.height, image.width]}
            output_line = f"{image_offset}\t{json.dumps(result, ensure_ascii=False)}\n"
            output.write(output_line)
            index.write(f"{offset}\n")
            offset += len(output_line.encode("utf-8"))
            written += 1
    print(f"Saved {written} teacher records to {args.out_tsv}")


if __name__ == "__main__":
    main()
