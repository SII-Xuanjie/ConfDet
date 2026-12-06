import argparse
import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

try:
    from tqdm import tqdm
except Exception:
    tqdm = None


DEFAULT_BOX_THRESHOLD = 0.25
DEFAULT_TEXT_THRESHOLD = 0.25

def get_args():
    parser = argparse.ArgumentParser(
        description="Grounding DINO adapter: eval.jsonl -> answer.jsonl"
    )
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--test_jsonl_path", type=str, required=True)
    parser.add_argument("--image_root_dir", type=str, default="")
    parser.add_argument("--save_path", type=str, required=True)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--end_idx", type=int, default=-1)
    parser.add_argument(
        "--query_mode",
        type=str,
        default="multi_category",
        choices=["per_category", "multi_category"],
        help="per_category is slower but more robust for review; multi_category is faster.",
    )
    parser.add_argument("--box_threshold", type=float, default=DEFAULT_BOX_THRESHOLD)
    parser.add_argument("--text_threshold", type=float, default=DEFAULT_TEXT_THRESHOLD)
    parser.add_argument(
        "--dtype",
        type=str,
        default="float32",
        choices=["auto", "bfloat16", "float16", "float32"],
        help="Use float32 for Grounding DINO by default. bfloat16 can trigger internal dtype mismatch in some Transformers builds.",
    )
    parser.add_argument("--device_map", type=str, default="auto")
    parser.add_argument("--attn_implementation", type=str, default="")
    return parser.parse_args()


def normalize_category_key(name: str) -> str:
    text = str(name).strip().lower().replace("_", " ")
    text = re.sub(r"\s+", " ", text)
    return text


def load_test_data(path: str) -> List[Dict[str, Any]]:
    data: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at {path}:{line_idx}") from e
    return data


def build_output_path(save_path: str, start_idx: int, end_idx: int) -> str:
    if not (start_idx == -1 and end_idx == -1):
        return save_path.replace(".jsonl", f"_{start_idx}_{end_idx}.jsonl")
    return save_path


def resolve_image_path(image_path: str, image_root_dir: str) -> str:
    if os.path.isabs(image_path):
        return image_path
    if not image_root_dir:
        return image_path
    return os.path.normpath(os.path.join(image_root_dir, image_path))


def pick_torch_dtype(dtype_name: str):
    import torch

    if dtype_name == "auto":
        return "auto"
    if dtype_name == "bfloat16":
        return torch.bfloat16
    if dtype_name == "float16":
        return torch.float16
    return torch.float32


def load_model_and_processor(args):
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    dtype_name = args.dtype
    if dtype_name == "bfloat16":
        print(
            "[WARN] Grounding DINO backend received --dtype bfloat16, "
            "but this often triggers Float/BFloat16 matmul mismatch in Transformers. "
            "Falling back to float32."
        )
        dtype_name = "float32"

    load_kwargs = {
        "trust_remote_code": True,
        "torch_dtype": pick_torch_dtype(dtype_name),
    }
    if args.device_map:
        load_kwargs["device_map"] = args.device_map
    if args.attn_implementation:
        load_kwargs["attn_implementation"] = args.attn_implementation

    try:
        model = AutoModelForZeroShotObjectDetection.from_pretrained(
            args.model_path, **load_kwargs
        )
    except TypeError:
        load_kwargs.pop("attn_implementation", None)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(
            args.model_path, **load_kwargs
        )

    model.eval()
    return model, processor


def model_device(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return "cpu"


def model_float_dtype(model):
    for param in model.parameters():
        if hasattr(param, "dtype") and param.is_floating_point():
            return param.dtype
    return None


def move_batch_to_device(batch, device, float_dtype=None):
    moved = {}
    for key, value in batch.items():
        if hasattr(value, "to"):
            if float_dtype is not None and hasattr(value, "is_floating_point") and value.is_floating_point():
                moved[key] = value.to(device=device, dtype=float_dtype)
            else:
                moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def build_grounding_text(categories: Sequence[str]) -> List[List[str]]:
    labels = []
    for category in categories:
        text = normalize_category_key(category)
        if text:
            labels.append(text)
    return [labels]


def canonicalize_label(label: str, categories: Sequence[str]) -> Optional[str]:
    norm_label = normalize_category_key(label)
    category_lookup = {
        normalize_category_key(category): str(category) for category in categories
    }
    if norm_label in category_lookup:
        return category_lookup[norm_label]
    norm_label = norm_label.replace("a ", "", 1).replace("an ", "", 1)
    return category_lookup.get(norm_label)


def sort_predictions(predictions: Dict[str, List[Dict[str, Any]]]) -> Dict[str, List[Dict[str, Any]]]:
    final: Dict[str, List[Dict[str, Any]]] = {}
    for category, items in predictions.items():
        kept = []
        seen = set()
        for item in sorted(
            items, key=lambda entry: entry.get("score_raw_01", 0.0), reverse=True
        ):
            bbox = item.get("bbox") or []
            key = (
                round(float(bbox[0]), 4),
                round(float(bbox[1]), 4),
                round(float(bbox[2]), 4),
                round(float(bbox[3]), 4),
                round(float(item.get("score_raw_01", 0.0)), 6),
            )
            if key in seen:
                continue
            seen.add(key)
            kept.append(item)
        if kept:
            final[category] = kept
    return final


def detect_with_grounding_dino(
    model,
    processor,
    image: Image.Image,
    categories: Sequence[str],
    args,
) -> Tuple[Dict[str, List[Dict[str, Any]]], List[Dict[str, Any]], str]:
    import torch

    text_labels = build_grounding_text(categories)
    prompt_text = ". ".join(text_labels[0]).strip()
    if prompt_text and not prompt_text.endswith("."):
        prompt_text = f"{prompt_text}."

    inputs = processor(images=image, text=text_labels, return_tensors="pt")
    inputs = move_batch_to_device(
        inputs,
        device=model_device(model),
        float_dtype=model_float_dtype(model),
    )

    with torch.inference_mode():
        outputs = model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs["input_ids"],
        threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        target_sizes=[(image.height, image.width)],
    )
    result = results[0]

    predictions: Dict[str, List[Dict[str, Any]]] = {}
    raw_items: List[Dict[str, Any]] = []
    text_labels_out = result.get("text_labels") or result.get("labels") or []
    for box, score, label in zip(
        result.get("boxes", []),
        result.get("scores", []),
        text_labels_out,
    ):
        if hasattr(box, "tolist"):
            box = box.tolist()
        score_value = float(score.item() if hasattr(score, "item") else score)
        label_text = str(label)
        category = canonicalize_label(label_text, categories)
        if category is None and len(categories) == 1:
            category = str(categories[0])
        if category is None:
            continue

        bbox = [float(v) for v in box[:4]]
        predictions.setdefault(category, []).append(
            {
                "bbox": bbox,
                "score": round(score_value * 100.0, 4),
                "score_raw": round(score_value * 100.0, 4),
                "score_raw_01": score_value,
            }
        )
        raw_items.append(
            {
                "label": label_text,
                "score_01": score_value,
                "bbox": bbox,
            }
        )

    return sort_predictions(predictions), raw_items, prompt_text


def inference_categories(
    model,
    processor,
    image_path: str,
    categories: Sequence[str],
    args,
) -> Tuple[Dict[str, List[Dict[str, Any]]], str, str]:
    with Image.open(image_path) as image_in:
        image = image_in.convert("RGB")

        if args.query_mode == "per_category":
            extracted_predictions: Dict[str, List[Dict[str, Any]]] = {}
            raw_parts: List[Dict[str, Any]] = []
            prompt_lines: List[str] = []
            for category in categories:
                parsed, raw_items, prompt_text = detect_with_grounding_dino(
                    model=model,
                    processor=processor,
                    image=image,
                    categories=[str(category)],
                    args=args,
                )
                if parsed.get(str(category)):
                    extracted_predictions[str(category)] = parsed[str(category)]
                raw_parts.append(
                    {
                        "category": str(category),
                        "prompt": prompt_text,
                        "detections": raw_items,
                    }
                )
                prompt_lines.append(prompt_text)
            return extracted_predictions, json.dumps(raw_parts, ensure_ascii=False), "\n".join(prompt_lines)

        extracted_predictions, raw_items, prompt_text = detect_with_grounding_dino(
            model=model,
            processor=processor,
            image=image,
            categories=categories,
            args=args,
        )
        return (
            extracted_predictions,
            json.dumps(
                {"prompt": prompt_text, "detections": raw_items},
                ensure_ascii=False,
            ),
            prompt_text,
        )


def iter_with_progress(items, total: int, desc: str):
    if tqdm is None:
        return items
    return tqdm(items, total=total, desc=desc)


def build_empty_prediction(entry: Dict[str, Any], question: str, raw_response: str) -> Dict[str, Any]:
    return {
        "image_path": entry.get("image_path"),
        "extracted_predictions": {},
        "gt": entry.get("gt", {}),
        "question": question,
        "dataset_name": entry.get("dataset_name"),
        "raw_response": raw_response,
        "task_name": entry.get("task_name"),
    }


def main():
    args = get_args()
    if args.box_threshold < 0.0 or args.box_threshold > 1.0:
        raise ValueError("--box_threshold must be within [0, 1].")
    if args.text_threshold < 0.0 or args.text_threshold > 1.0:
        raise ValueError("--text_threshold must be within [0, 1].")

    save_path = build_output_path(args.save_path, args.start_idx, args.end_idx)
    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    test_data = load_test_data(args.test_jsonl_path)
    if args.start_idx == -1 and args.end_idx == -1:
        selected = test_data
    elif args.end_idx == -1:
        selected = test_data[args.start_idx :]
    else:
        selected = test_data[args.start_idx : args.end_idx]

    model, processor = load_model_and_processor(args)
    predictions: List[Dict[str, Any]] = []

    for entry in iter_with_progress(selected, len(selected), "Processing test entries"):
        image_path = entry["image_path"]
        categories = entry.get("categories", []) or []
        full_image_path = resolve_image_path(image_path, args.image_root_dir)

        if not os.path.exists(full_image_path):
            raise FileNotFoundError(full_image_path)

        try:
            extracted_predictions, raw_response, question = inference_categories(
                model=model,
                processor=processor,
                image_path=full_image_path,
                categories=categories,
                args=args,
            )
            predictions.append(
                {
                    "image_path": image_path,
                    "extracted_predictions": extracted_predictions,
                    "gt": entry.get("gt", {}),
                    "question": question,
                    "dataset_name": entry.get("dataset_name"),
                    "raw_response": raw_response,
                    "task_name": entry.get("task_name"),
                }
            )
        except Exception as exc:
            raise RuntimeError(f"Inference failed for {image_path}") from exc

    with open(save_path, "w", encoding="utf-8") as f:
        for prediction in predictions:
            f.write(json.dumps(prediction, ensure_ascii=False) + "\n")

    print(f"Saved {len(predictions)} predictions to {save_path}")


if __name__ == "__main__":
    main()
