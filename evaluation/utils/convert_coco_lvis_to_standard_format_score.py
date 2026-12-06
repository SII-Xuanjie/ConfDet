import argparse, json, os
from typing import Dict, List
from tqdm import tqdm

def load_coco_categories(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        coco = json.load(f)
    name_to_id = {cat["name"].lower().replace("_", " "): cat["id"] for cat in coco["categories"]}
    id_to_name = {cat["id"]: cat["name"] for cat in coco["categories"]}
    return {"data": coco, "name_to_id": name_to_id, "id_to_name": id_to_name}

def get_image_basename(img: Dict) -> str:
    for key in ("file_name", "coco_url", "url"):
        value = img.get(key)
        if isinstance(value, str) and value:
            return os.path.basename(value)
    raise KeyError(
        "Expected one of image['file_name'], image['coco_url'], or image['url']"
    )

def build_image_path_to_id(coco_data: Dict) -> Dict[str,int]:
    return {get_image_basename(img): img["id"] for img in coco_data["images"]}

def parse_args():
    p = argparse.ArgumentParser(description="Convert prediction JSONL (with score) to FastEval TSV.")
    p.add_argument("--our_pred_jsonl", type=str, required=True)
    p.add_argument("--coco_json", type=str, required=True)
    p.add_argument("--out_tsv", type=str, required=True)
    p.add_argument("--positive_only", action="store_true")
    return p.parse_args()

def main():
    args = parse_args()
    info = load_coco_categories(args.coco_json)
    coco_data = info["data"]; name_to_id = info["name_to_id"]; id_to_name = info["id_to_name"]
    image_path_to_id = build_image_path_to_id(coco_data)

    image_id_to_cat_ids: Dict[int, List[int]] = {}
    for ann in coco_data["annotations"]:
        image_id = ann["image_id"]; cat_id = ann["category_id"]
        image_id_to_cat_ids.setdefault(image_id, []).append(cat_id)

    final_result: Dict[int, List[Dict]] = {}
    with open(args.our_pred_jsonl, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Converting predictions to FastEval TSV"):
            data = json.loads(line)
            image_path = os.path.basename(data.get("image_path") or data.get("image_name", ""))
            if image_path not in image_path_to_id:
                raise ValueError(f"Image path {image_path} not found in coco json")
            image_id = image_path_to_id[image_path]

            extracted = data.get("extracted_predictions", {})
            entries: List[Dict] = []
            for cate_name, coords in extracted.items():
                cate_key = str(cate_name).lower().replace("_", " ")
                if cate_key not in name_to_id:
                    continue
                cat_id = name_to_id[cate_key]
                for coord in coords:

                    if isinstance(coord, dict) and "bbox" in coord:
                        bbox = coord["bbox"]
                        score = coord.get("score", None)
                    else:
                        bbox = coord
                        score = None
                    try:
                        x1, y1, x2, y2 = bbox
                    except Exception:
                        continue
                    w = x2 - x1; h = y2 - y1
                    if args.positive_only and cat_id not in image_id_to_cat_ids.get(image_id, []):
                        continue
                    conf = 0.2 if score is None else max(0.0, min(1.0, score / 100.0))
                    entries.append({"class": id_to_name[cat_id], "conf": conf, "rect": [x1, y1, w, h]})
            final_result[image_id] = entries

    os.makedirs(os.path.dirname(args.out_tsv) or ".", exist_ok=True)
    with open(args.out_tsv, "w", encoding="utf-8") as f:
        for image_id, results in final_result.items():
            f.write(f"{image_id}\t{json.dumps(results, ensure_ascii=False)}\n")
    print(f"Saved FastEval TSV to: {args.out_tsv}")

if __name__ == "__main__":
    main()
