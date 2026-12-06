#!/usr/bin/env python


import argparse
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_tsv", required=True, type=str)
    parser.add_argument("--output_tsv", required=True, type=str)
    parser.add_argument("--lineidx_path", type=str, default=None)
    return parser.parse_args()


def normalize_box(box):
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None, False
    x0, y0, x1, y1 = box
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return [x0, y0, x1, y1], True


def main():
    args = parse_args()
    input_tsv = Path(args.input_tsv)
    output_tsv = Path(args.output_tsv)
    output_tsv.parent.mkdir(parents=True, exist_ok=True)
    lineidx_path = (
        Path(args.lineidx_path)
        if args.lineidx_path
        else Path(str(output_tsv) + ".lineidx")
    )

    total_lines = 0
    parsed_lines = 0
    fixed_boxes = 0
    skipped_boxes = 0
    invalid_lines = 0
    offset = 0

    with input_tsv.open("r", encoding="utf-8") as fin, output_tsv.open(
        "w", encoding="utf-8"
    ) as fout, lineidx_path.open("w", encoding="utf-8") as fidx:
        for line in fin:
            total_lines += 1
            line = line.rstrip("\n")
            if not line:
                continue
            if "\t" not in line:
                invalid_lines += 1
                out_line = line + "\n"
                fout.write(out_line)
                fidx.write(str(offset) + "\n")
                offset += len(out_line.encode("utf-8"))
                continue
            img_idx, payload = line.split("\t", 1)
            try:
                data = json.loads(payload)
            except Exception:
                invalid_lines += 1
                out_line = line + "\n"
                fout.write(out_line)
                fidx.write(str(offset) + "\n")
                offset += len(out_line.encode("utf-8"))
                continue

            boxes = data.get("boxes", [])
            new_boxes = []
            for box_info in boxes:
                if not isinstance(box_info, dict):
                    skipped_boxes += 1
                    continue
                bbox = box_info.get("bbox")
                fixed, ok = normalize_box(bbox)
                if not ok:
                    skipped_boxes += 1
                    continue
                if fixed != bbox:
                    fixed_boxes += 1
                new_box = dict(box_info)
                new_box["bbox"] = fixed
                new_boxes.append(new_box)
            data["boxes"] = new_boxes

            out_line = f"{img_idx}\t{json.dumps(data, ensure_ascii=True)}\n"
            fout.write(out_line)
            fidx.write(str(offset) + "\n")
            offset += len(out_line.encode("utf-8"))
            parsed_lines += 1

    print(
        "done.",
        f"total_lines={total_lines}",
        f"parsed_lines={parsed_lines}",
        f"fixed_boxes={fixed_boxes}",
        f"skipped_boxes={skipped_boxes}",
        f"invalid_lines={invalid_lines}",
    )
    print(f"output_tsv={output_tsv}")
    print(f"lineidx={lineidx_path}")


if __name__ == "__main__":
    main()
