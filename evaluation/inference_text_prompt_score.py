import argparse
import json
import os
import re
from pathlib import Path

from PIL import Image


DEFAULT_PROMPT = "You are a helpful assistant"
BOX_PATTERN = re.compile(
    r"<\s*(\d+)\s*>\s*<\s*(\d+)\s*>\s*<\s*(\d+)\s*>\s*<\s*(\d+)\s*>"
    r"(?:\s*<\s*score[_-]?(\d+)\s*>)?",
    re.IGNORECASE,
)
OBJECT_PATTERN = re.compile(
    r"<\|object_ref_start\|>\s*([^<]+?)\s*<\|object_ref_end\|>"
    r"\s*<\|box_start\|>(.*?)<\|box_end\|>",
    re.DOTALL,
)


def get_args():
    parser = argparse.ArgumentParser(description="Run score-token detection inference.")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--test_jsonl_path", type=str, required=True)
    parser.add_argument("--image_root_dir", type=str, default=".")
    parser.add_argument("--save_path", type=str, required=True)
    parser.add_argument("--output_box_format", type=str, default="xyxy", choices=["xyxy"])
    parser.add_argument("--max_new_tokens", type=int, default=4096)
    parser.add_argument("--max_model_len", type=int, default=16384)
    parser.add_argument("--min_pixels", type=int, default=16 * 28 * 28)
    parser.add_argument("--max_pixels", type=int, default=2560 * 28 * 28)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--end_idx", type=int, default=-1)
    parser.add_argument(
        "--question",
        type=str,
        default=(
            "Detect [OBJ]. Return boxes as [x0,y0,x1,y1] and a confidence "
            "score 0-100 using <score_xx>."
        ),
    )
    parser.add_argument("--system_prompt", type=str, default=DEFAULT_PROMPT)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.8)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    return parser.parse_args()


def run_inference(
    image,
    prompt,
    system_prompt=DEFAULT_PROMPT,
    min_pixels=16 * 28 * 28,
    max_pixels=1280 * 28 * 28,
):
    from qwen_vl_utils import process_vision_info

    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image,
                    "min_pixels": min_pixels,
                    "max_pixels": max_pixels,
                },
                {"type": "text", "text": prompt},
            ],
        },
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, _video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, padding=True, return_tensors="pt")
    outputs = model.generate(
        [{"prompt": text, "multi_modal_data": {"image": image_inputs}}],
        sampling_params=sampling_params,
    )
    generated_text = outputs[0].outputs[0].text
    input_height = int(inputs["image_grid_thw"][0][1]) * 14
    input_width = int(inputs["image_grid_thw"][0][2]) * 14
    return generated_text, input_height, input_width, text


def parse_prediction(
    text, w, h, input_height=None, input_width=None, output_box_format="xyxy", task_name=None
):
    result = {}
    text = (text or "").split("<|im_end|>")[0]
    matches = OBJECT_PATTERN.findall(text)
    for category, box_text in matches:
        _process_box_text(category, box_text, result, w, h)
    if not matches and text.count("<|object_ref_start|>") == 1:
        incomplete_pattern = re.compile(
            r"<\|object_ref_start\|>\s*([^<]+?)\s*<\|object_ref_end\|>"
            r"\s*<\|box_start\|>(.*?)$",
            re.DOTALL,
        )
        match = incomplete_pattern.search(text)
        if match:
            category, box_text = match.groups()
            _process_box_text(category, box_text, result, w, h)
    return result


def _process_box_text(category, box_text, result, w, h):
    category = category.strip()
    boxes = []
    for match in BOX_PATTERN.finditer(box_text):
        x0, y0, x1, y1, score = match.groups()
        x0, y0, x1, y1 = map(int, (x0, y0, x1, y1))
        if not (0 <= x0 < x1 <= 999 and 0 <= y0 < y1 <= 999):
            continue
        score_int = None if score is None else max(0, min(100, int(score)))
        boxes.append(
            {
                "bbox": [
                    x0 / 999.0 * w,
                    y0 / 999.0 * h,
                    x1 / 999.0 * w,
                    y1 / 999.0 * h,
                ],
                "score": score_int,
            }
        )
    if boxes:
        result.setdefault(category, []).extend(boxes)
    return result


def load_test_data(path):
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def resolve_image_path(image_root_dir: str, image_path: str) -> str:
    path = Path(image_path)
    if path.is_absolute() or not image_root_dir:
        return str(path)
    return str(Path(image_root_dir) / path)


def select_entries(data, start_idx, end_idx):
    if start_idx == -1 and end_idx == -1:
        return data
    if start_idx < 0 or (end_idx != -1 and end_idx < start_idx):
        raise ValueError("Expected 0 <= start_idx <= end_idx, or -1 for an open end.")
    return data[start_idx:] if end_idx == -1 else data[start_idx:end_idx]


if __name__ == "__main__":
    args = get_args()
    if not (args.start_idx == -1 and args.end_idx == -1):
        path = Path(args.save_path)
        args.save_path = str(path.with_name(f"{path.stem}_{args.start_idx}_{args.end_idx}{path.suffix}"))
    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)

    from tqdm import tqdm
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    model = LLM(
        model=args.model_path,
        tokenizer=args.model_path,
        tokenizer_mode="slow",
        limit_mm_per_prompt={"image": 10, "video": 10},
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
        trust_remote_code=True,
    )
    sampling_params = SamplingParams(
        max_tokens=args.max_new_tokens,
        top_p=0.8,
        repetition_penalty=1.05,
        top_k=1,
        temperature=0.0,
        skip_special_tokens=False,
        stop=["<|im_end|>", "<0><0><0><0>"],
    )
    processor = AutoProcessor.from_pretrained(
        args.model_path, min_pixels=args.min_pixels, max_pixels=args.max_pixels, use_fast=False
    )

    test_data = load_test_data(args.test_jsonl_path)
    selected = select_entries(test_data, args.start_idx, args.end_idx)

    predictions = []
    for entry in tqdm(selected, desc="Processing test entries"):
        image_path = entry["image_path"]
        categories = entry["categories"]
        gt = entry["gt"]
        dataset_name = entry["dataset_name"]
        task_name = entry["task_name"]
        full_image_path = resolve_image_path(args.image_root_dir, image_path)
        if not os.path.exists(full_image_path):
            raise FileNotFoundError(f"Image not found: {full_image_path}")

        image = Image.open(full_image_path).convert("RGB")
        w, h = image.size
        question = args.question.replace("[OBJ]", ", ".join(categories))
        output, input_height, input_width, _chat_text = run_inference(
            image,
            question,
            system_prompt=args.system_prompt,
            min_pixels=args.min_pixels,
            max_pixels=args.max_pixels,
        )
        try:
            extracted_predictions = parse_prediction(
                output,
                w,
                h,
                input_height,
                input_width,
                args.output_box_format,
            )
        except Exception as exc:
            print(f"Parse failed for {image_path}: {exc}")
            extracted_predictions = {}

        prediction = {
            "image_path": image_path,
            "extracted_predictions": extracted_predictions,
            "gt": gt.get("gt_mask", gt) if isinstance(gt, dict) else gt,
            "question": question,
            "dataset_name": dataset_name,
            "raw_response": output,
            "task_name": task_name,
        }
        predictions.append(prediction)

    with open(args.save_path, "a", encoding="utf-8") as handle:
        for prediction in predictions:
            handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
    print(f"Saved {len(predictions)} predictions to {args.save_path}")
