import random
from typing import Dict, List


class GroundingTaskFn(object):


    def __init__(
        self,
        task_prompts,
        image_min_pixels,
        image_max_pixels,
        extra_categories: List = None,
        **kwargs,
    ):
        self.min_pixels = image_min_pixels
        self.max_pixels = image_max_pixels
        self.task_prompts = task_prompts
        self.extra_categories = extra_categories

        if extra_categories is not None:

            self.extra_categories = [
                self.modify_cateogry_name(category_name)
                for category_name in extra_categories
            ]

    def modify_cateogry_name(self, category_name: str):

        try:
            if "/" in category_name:

                category_name = category_name.split("/")[0]
            category_name = category_name.replace("_", " ").replace(",", "")
        except Exception as e:
            raise ValueError(f"Error modifying category name: {category_name}")
        return category_name

    def convert_boxes_from_absolute_to_normalized_bins(
        self, gt_boxes, ori_width, ori_height
    ):


        normalized_gt_boxes = []
        for box in gt_boxes:

            x0, y0, x1, y1 = box
            x0_norm = x0 / ori_width
            x1_norm = x1 / ori_width
            y0_norm = y0 / ori_height
            y1_norm = y1 / ori_height


            x0_norm = max(0.0, min(1.0, x0_norm))
            x1_norm = max(0.0, min(1.0, x1_norm))
            y0_norm = max(0.0, min(1.0, y0_norm))
            y1_norm = max(0.0, min(1.0, y1_norm))


            x0_bin = int(x0_norm * 999)
            y0_bin = int(y0_norm * 999)
            x1_bin = int(x1_norm * 999)
            y1_bin = int(y1_norm * 999)


            x0_bin = max(0, min(999, x0_bin))
            y0_bin = max(0, min(999, y0_bin))
            x1_bin = max(0, min(999, x1_bin))
            y1_bin = max(0, min(999, y1_bin))

            normalized_gt_boxes.append([x0_bin, y0_bin, x1_bin, y1_bin])


        normalized_gt_boxes.sort(key=lambda box: box[0])


        word_mapped_boxes = []
        for box in normalized_gt_boxes:
            x0_bin, y0_bin, x1_bin, y1_bin = box

            if x1_bin < x0_bin or y1_bin < y0_bin:
                print(
                    f"x1_bin <= x0_bin or y1_bin <= y0_bin: {x1_bin} <= {x0_bin} or {y1_bin} <= {y0_bin}"
                )
                print(f"box: {box}")
                print(f"normalized_gt_boxes: {normalized_gt_boxes}")
                print(f"ori_width: {ori_width}, ori_height: {ori_height}")
            word_mapped_boxes.append(
                "".join(
                    [
                        f"<{x0_bin}>",
                        f"<{y0_bin}>",
                        f"<{x1_bin}>",
                        f"<{y1_bin}>",
                    ]
                )
            )

        return word_mapped_boxes

    def compose_answer(self, qa_pair):

        answer = []
        for category_name, bboxes in qa_pair.items():

            if bboxes is None or len(bboxes) == 0:

                answer.append(
                    f"<|object_ref_start|>{category_name}<|object_ref_end|><|box_start|>None<|box_end|>"
                )
            else:

                bbox_strings = []
                for bbox in bboxes:

                    bbox_strings.append(bbox)
                bboxes_formatted = ",".join(bbox_strings)

                answer.append(
                    f"<|object_ref_start|>{category_name}<|object_ref_end|><|box_start|>{bboxes_formatted}<|box_end|>"
                )
        return ", ".join(answer)

    def step1_compose_qa_pair(self, annotations, ori_width, ori_height):


        positive_categories = set()
        qa_pair = {}

        for box, label in zip(annotations["boxes"], annotations["labels"]):
            category_name = self.modify_cateogry_name(label)

            positive_categories.add(category_name)
            if category_name not in qa_pair:
                qa_pair[category_name] = []
            qa_pair[category_name].append(box)


        if self.extra_categories is not None:

            negative_categories = set(self.extra_categories) - positive_categories


            for cat in negative_categories:
                qa_pair[cat] = None


        for category_name, bboxes in qa_pair.items():
            if bboxes is not None:
                qa_pair[category_name] = (
                    self.convert_boxes_from_absolute_to_normalized_bins(
                        bboxes, ori_width, ori_height
                    )
                )


        qa_pair = dict(sorted(qa_pair.items(), key=lambda x: random.random()))

        return qa_pair

    def __call__(self, example, ori_width, ori_height):


        qa_pair = self.step1_compose_qa_pair(
            example["annotations"], ori_width, ori_height
        )


        question = random.choice(self.task_prompts)
        conversations = []
        questioned_categories = list(qa_pair.keys())
        question = question.replace("[OBJ]", ", ".join(questioned_categories))


        conversation_from_human = {}
        conversation_from_human["from"] = "human"
        conversation_from_human["value"] = f"<image>\n{question}"
        conversations.append(conversation_from_human)

        conversation_from_gpt = {}
        conversation_from_gpt["from"] = "gpt"
        answer = self.compose_answer(qa_pair)
        conversation_from_gpt["value"] = answer
        conversations.append(conversation_from_gpt)
        example["conversations"] = conversations
        return example
