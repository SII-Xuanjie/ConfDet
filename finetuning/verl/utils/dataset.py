# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# SPDX-License-Identifier: Apache-2.0
# ConfDet adaptation; see NOTICE and licenses/Apache-2.0.txt.

import json
import math
from base64 import b64decode
from collections import defaultdict
from io import BytesIO
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from jinja2 import Template
from PIL import Image
from PIL.Image import Image as ImageObject
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer, ProcessorMixin


from . import torch_functional as VF


def get_rope_index(
    processor: "Qwen2VLProcessor",
    input_ids: torch.Tensor,
    image_grid_thw: Optional[torch.Tensor] = None,
    video_grid_thw: Optional[torch.Tensor] = None,
    second_per_grid_ts: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:

    spatial_merge_size = processor.image_processor.merge_size
    tokens_per_second = 2
    image_token_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    video_token_id = processor.tokenizer.convert_tokens_to_ids("<|video_pad|>")
    vision_start_token_id = processor.tokenizer.convert_tokens_to_ids(
        "<|vision_start|>"
    )
    if input_ids is not None and (
        image_grid_thw is not None or video_grid_thw is not None
    ):
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)

        position_ids = torch.ones(
            3, input_ids.size(0), dtype=input_ids.dtype, device=input_ids.device
        )
        image_index, video_index = 0, 0
        input_ids = input_ids[attention_mask == 1]
        image_nums, video_nums = 0, 0
        vision_start_indices = torch.argwhere(input_ids == vision_start_token_id)
        vision_tokens = input_ids[vision_start_indices + 1]
        image_nums = (vision_tokens == image_token_id).sum()
        video_nums = (vision_tokens == video_token_id).sum()
        input_tokens = input_ids.tolist()
        llm_pos_ids_list: list = []
        st = 0
        remain_images, remain_videos = image_nums, video_nums
        for _ in range(image_nums + video_nums):
            if image_token_id in input_tokens and remain_images > 0:
                ed_image = input_tokens.index(image_token_id, st)
            else:
                ed_image = len(input_tokens) + 1
            if video_token_id in input_tokens and remain_videos > 0:
                ed_video = input_tokens.index(video_token_id, st)
            else:
                ed_video = len(input_tokens) + 1
            if ed_image < ed_video:
                t, h, w = (
                    image_grid_thw[image_index][0],
                    image_grid_thw[image_index][1],
                    image_grid_thw[image_index][2],
                )
                second_per_grid_t = 0
                image_index += 1
                remain_images -= 1
                ed = ed_image
            else:
                t, h, w = (
                    video_grid_thw[video_index][0],
                    video_grid_thw[video_index][1],
                    video_grid_thw[video_index][2],
                )
                if second_per_grid_ts is not None:
                    second_per_grid_t = second_per_grid_ts[video_index]
                else:
                    second_per_grid_t = 1.0

                video_index += 1
                remain_videos -= 1
                ed = ed_video

            llm_grid_t, llm_grid_h, llm_grid_w = (
                t.item(),
                h.item() // spatial_merge_size,
                w.item() // spatial_merge_size,
            )
            text_len = ed - st

            st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
            llm_pos_ids_list.append(
                torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx
            )

            t_index = (
                torch.arange(llm_grid_t).view(-1, 1).expand(-1, llm_grid_h * llm_grid_w)
            )
            t_index = (t_index * second_per_grid_t * tokens_per_second).long().flatten()
            h_index = (
                torch.arange(llm_grid_h)
                .view(1, -1, 1)
                .expand(llm_grid_t, -1, llm_grid_w)
                .flatten()
            )
            w_index = (
                torch.arange(llm_grid_w)
                .view(1, 1, -1)
                .expand(llm_grid_t, llm_grid_h, -1)
                .flatten()
            )
            llm_pos_ids_list.append(
                torch.stack([t_index, h_index, w_index]) + text_len + st_idx
            )
            st = ed + llm_grid_t * llm_grid_h * llm_grid_w

        if st < len(input_tokens):
            st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
            text_len = len(input_tokens) - st
            llm_pos_ids_list.append(
                torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx
            )

        llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
        position_ids[..., attention_mask == 1] = llm_positions.to(position_ids.device)
    else:
        if attention_mask is not None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            position_ids = position_ids.unsqueeze(0).expand(3, -1).to(input_ids.device)
        else:
            position_ids = (
                torch.arange(input_ids.shape[1], device=input_ids.device)
                .view(1, -1)
                .expand(3, -1)
            )

    return position_ids


def collate_fn(features: List[Dict[str, Any]]) -> Dict[str, Any]:
    tensors = defaultdict(list)
    non_tensors = defaultdict(list)
    for feature in features:
        for key, value in feature.items():
            if isinstance(value, torch.Tensor):
                tensors[key].append(value)
            else:
                non_tensors[key].append(value)

    for key, value in tensors.items():
        tensors[key] = torch.stack(value, dim=0)

    for key, value in non_tensors.items():
        non_tensors[key] = np.array(value, dtype=object)

    return {**tensors, **non_tensors}


class ImageProcessMixin:
    max_pixels: int
    min_pixels: int

    def process_image(self, image) -> ImageObject:

        if (image.width * image.height) > self.max_pixels:
            resize_factor = math.sqrt(self.max_pixels / (image.width * image.height))
            width, height = int(image.width * resize_factor), int(
                image.height * resize_factor
            )
            image = image.resize((width, height))

        if (image.width * image.height) < self.min_pixels:
            resize_factor = math.sqrt(self.min_pixels / (image.width * image.height))
            width, height = int(image.width * resize_factor), int(
                image.height * resize_factor
            )
            image = image.resize((width, height))

        if image.mode != "RGB":
            image = image.convert("RGB")

        return image


class TSVRLHFDataset(Dataset, ImageProcessMixin):


    def __init__(
        self,
        image_tsv_file,
        anno_tsv_file,
        anno_idx_file,
        tokenizer: PreTrainedTokenizer,
        processor: Optional[ProcessorMixin],
        max_prompt_length: int = 4096,
        truncation: str = "error",
        format_prompt: Optional[str] = None,
        max_pixels: Optional[int] = None,
        min_pixels: Optional[int] = None,
        filter_overlong_prompts: bool = True,
        reward_name: str = "box_iou",
        dataset_name: str = "custom_grounding",
        task_fn=None,
    ):
        self.tokenizer = tokenizer
        self.processor = processor
        self.max_prompt_length = max_prompt_length
        self.truncation = truncation
        self.max_pixels = max_pixels
        self.min_pixels = min_pixels
        self.filter_overlong_prompts = filter_overlong_prompts
        self.reward_name = reward_name
        self.dataset_name = dataset_name


        if task_fn is not None:
            from finetuning.engine.registry import BUILDER

            self.task_fn = BUILDER.build(task_fn)
        else:
            self.task_fn = None

        self.dataset = []
        with open(anno_idx_file) as f:
            for line in f:
                self.dataset.append(int(line.strip()))

        self.img_handle = None
        self.ann_handle = None
        self.img_tsv_file = image_tsv_file
        self.ann_tsv_file = anno_tsv_file

        self.format_prompt = None
        if format_prompt:
            with open(format_prompt, encoding="utf-8") as f:
                self.format_prompt = f.read()

    def _build_messages(self, example: Dict[str, Any]) -> List[Dict[str, Any]]:

        prompt_str: str = example.get("prompt", "")
        if self.format_prompt:
            format_prompt = Template(self.format_prompt.strip())
            prompt_str = format_prompt.render(content=prompt_str)

        content_list = []
        for i, content in enumerate(prompt_str.split("<image>")):
            if i != 0:
                content_list.append({"type": "image"})

            if content:
                content_list.append({"type": "text", "text": content})

        return [{"role": "user", "content": content_list}]

    def __len__(self):
        return len(self.dataset)

    def load_image_and_anno(self, idx):
        ann_line_idx = self.dataset[idx]
        if self.ann_handle is None:
            self.ann_handle = open(self.ann_tsv_file)
        self.ann_handle.seek(ann_line_idx)

        img_line_idx, ann = self.ann_handle.readline().strip().split("\t")
        img_line_idx = int(img_line_idx)
        if self.img_handle is None:
            self.img_handle = open(self.img_tsv_file)
        self.img_handle.seek(img_line_idx)
        img = self.img_handle.readline().strip().split("\t")[1]
        if img.startswith("b'"):
            img = img[1:-1]
        img = BytesIO(b64decode(img))
        image = Image.open(img).convert("RGB")
        data_dict = json.loads(ann)
        return image, data_dict

    def _convert_grounding_to_grpo_format(self, raw_data_dict, image_size=None):


        boxes_by_label = defaultdict(list)
        scores_by_label = defaultdict(list)
        boxes = raw_data_dict.get("boxes", [])
        labels = raw_data_dict.get("labels", [])
        scores = raw_data_dict.get("scores", None)


        for idx, (box, label) in enumerate(zip(boxes, labels)):
            if self.task_fn is not None:
                label = self.task_fn.modify_cateogry_name(label)
            box_list = box.tolist() if isinstance(box, np.ndarray) else box
            boxes_by_label[label].append(box_list)
            if scores is not None:
                score = scores[idx] if idx < len(scores) else None
                scores_by_label[label].append(score)


        answer_dict = {}
        for label, boxes_list in boxes_by_label.items():
            answer_entry = {"boxes": boxes_list}
            if scores is not None:
                answer_entry["scores"] = scores_by_label.get(
                    label, [None] * len(boxes_list)
                )
            answer_dict[label] = answer_entry


        if image_size is not None:
            height, width = image_size
        else:
            size = raw_data_dict.get("size", (800, 800))
            if isinstance(size, (list, tuple)):
                height, width = size
            else:
                height, width = 800, 800

        grpo_answer = {
            "raw_image_size": [width, height],
            "resized_image_size": [width, height],
            "answer": answer_dict,
            "reward_name": "box_iou",
            "dataset_name": raw_data_dict.get("dataset_name", "custom_grounding"),
        }

        return grpo_answer

    def _convert_raw_tsv_to_grounding(self, data_dict):

        boxes = []
        labels = []
        scores = []

        if "boxes" in data_dict:
            for anno in data_dict["boxes"]:
                boxes.append(anno.get("bbox", []))
                labels.append(anno.get("phrase", anno.get("caption", "")))
                scores.append(anno.get("score", None))

        return boxes, labels, scores

    def __getitem__(self, index):

        image_pil, data_dict = self.load_image_and_anno(index)


        raw_boxes, labels, scores = self._convert_raw_tsv_to_grounding(data_dict)
        img_width, img_height = image_pil.size
        image_size = (img_height, img_width)

        grounding_data = {
            "boxes": np.array(raw_boxes),
            "labels": labels,
            "scores": scores,
            "size": image_size,
        }


        if self.task_fn is not None:
            example = {"annotations": grounding_data}
            example_with_conversations = self.task_fn(example, img_width, img_height)

            conversations = example_with_conversations.get("conversations", [])
            if conversations:

                for conv in conversations:
                    if conv.get("from") == "human":
                        prompt = conv.get("value", "")
                        data_dict["prompt"] = prompt
                        break


        grpo_answer = self._convert_grounding_to_grpo_format(grounding_data, image_size)

        data_dict["answer"] = json.dumps(grpo_answer)

        messages = self._build_messages(data_dict)

        prompt = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        images = [self.process_image(image_pil)]
        model_inputs = self.processor(
            images, [prompt], add_special_tokens=False, return_tensors="pt"
        )
        input_ids = model_inputs.pop("input_ids")[0]
        attention_mask = model_inputs.pop("attention_mask")[0]
        data_dict["multi_modal_data"] = {"image": images}
        data_dict["multi_modal_inputs"] = dict(model_inputs)

        if (
            self.processor is not None
            and self.processor.image_processor.__class__.__name__
            == "Qwen2VLImageProcessor"
        ):

            position_ids = get_rope_index(
                self.processor,
                input_ids=input_ids,
                image_grid_thw=model_inputs.get("image_grid_thw"),
                attention_mask=attention_mask,
            )
        else:
            position_ids = torch.clip(
                attention_mask.cumsum(dim=0) - 1, min=0, max=None
            )

        input_ids, attention_mask, position_ids = VF.postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            max_length=self.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.truncation,
        )
        raw_prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        if len(raw_prompt_ids) > self.max_prompt_length:
            if self.truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-self.max_prompt_length :]
            elif self.truncation == "right":
                raw_prompt_ids = raw_prompt_ids[: self.max_prompt_length]
            elif self.truncation == "error":
                raise RuntimeError(
                    f"Prompt length {len(raw_prompt_ids)} is longer than {self.max_prompt_length}."
                )
        data_dict["input_ids"] = input_ids
        data_dict["attention_mask"] = attention_mask
        data_dict["position_ids"] = position_ids
        data_dict["raw_prompt_ids"] = raw_prompt_ids
        data_dict["ground_truth"] = json.loads(data_dict.pop("answer"))
        data_dict["ground_truth"]["reward_name"] = self.reward_name
        return data_dict
