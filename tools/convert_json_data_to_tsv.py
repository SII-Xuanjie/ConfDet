import argparse
import base64
import io
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from PIL import Image


def try_load_coco_records(json_path: Path) -> Optional[List[Dict]]:
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or "images" not in data or "annotations" not in data:
        return None

    cat_id_to_name = {
        category["id"]: category.get("name", str(category["id"]))
        for category in data.get("categories", [])
    }
    image_id_to_file = {
        image["id"]: image["file_name"]
        for image in data.get("images", [])
        if "id" in image and "file_name" in image
    }
    image_id_to_boxes = defaultdict(list)
    for annotation in data.get("annotations", []):
        image_id = annotation.get("image_id")
        if image_id not in image_id_to_file:
            continue
        bbox = annotation.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue
        x, y, w, h = bbox
        phrase = cat_id_to_name.get(annotation.get("category_id"), "object")
        image_id_to_boxes[image_id].append(
            {"bbox": [x, y, x + w, y + h], "phrase": phrase}
        )

    return [
        {
            "image_name": file_name,
            "annotation": {"boxes": image_id_to_boxes.get(image_id, [])},
        }
        for image_id, file_name in image_id_to_file.items()
    ]


def iter_jsonl_records(json_path: Path) -> Iterable[Dict]:
    with json_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {json_path}:{line_no}") from exc


def encode_image_to_base64(path: Path) -> str:
    image = Image.open(path).convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def write_sample(
    image_root: Path,
    image_name: str,
    annotation: Dict,
    image_tsv,
    ann_tsv,
    lineidx,
    image_offset: int,
    ann_offset: int,
) -> tuple[int, int, bool]:
    image_path = image_root / image_name
    if not image_path.exists():
        print(f"Warning: image not found, skipping: {image_path}")
        return image_offset, ann_offset, False

    image_base64 = encode_image_to_base64(image_path)
    image_line = f"{image_offset}\t{image_base64}\n"
    ann_line = f"{image_offset}\t{json.dumps(annotation, ensure_ascii=False)}\n"

    image_tsv.write(image_line)
    ann_tsv.write(ann_line)
    lineidx.write(f"{ann_offset}\n")

    return (
        image_offset + len(image_line.encode("utf-8")),
        ann_offset + len(ann_line.encode("utf-8")),
        True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert detection JSONL/COCO JSON to TSV.")
    parser.add_argument("--json_file", type=Path, required=True)
    parser.add_argument("--image_root_path", type=Path, required=True)
    parser.add_argument("--save_image_tsv_path", type=Path, required=True)
    parser.add_argument("--save_ann_tsv_path", type=Path, required=True)
    parser.add_argument("--save_ann_lineidx_path", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for path in (
        args.save_image_tsv_path,
        args.save_ann_tsv_path,
        args.save_ann_lineidx_path,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)

    records = try_load_coco_records(args.json_file)
    if records is None:
        records = list(iter_jsonl_records(args.json_file))

    image_offset = 0
    ann_offset = 0
    written = 0
    with args.save_image_tsv_path.open("w", encoding="utf-8") as image_tsv, args.save_ann_tsv_path.open(
        "w", encoding="utf-8"
    ) as ann_tsv, args.save_ann_lineidx_path.open("w", encoding="utf-8") as lineidx:
        for record in records:
            image_name = record.get("image_name")
            annotation = record.get("annotation")
            if not image_name or not isinstance(annotation, dict):
                continue
            image_offset, ann_offset, ok = write_sample(
                args.image_root_path,
                str(image_name),
                annotation,
                image_tsv,
                ann_tsv,
                lineidx,
                image_offset,
                ann_offset,
            )
            written += int(ok)

    print(f"Conversion completed. records_written={written}")
    print(f"image_tsv={args.save_image_tsv_path}")
    print(f"ann_tsv={args.save_ann_tsv_path}")
    print(f"ann_lineidx={args.save_ann_lineidx_path}")


if __name__ == "__main__":
    main()
