import math
import random

from .grounding_task import GroundingTaskFn


def normalize_score_token_value(score) -> int:
    if score is None:
        return 0
    try:
        value = float(score)
    except Exception:
        return 0
    if math.isnan(value):
        return 0
    return int(max(0, min(100, value)))


class GroundingTaskWithScore(GroundingTaskFn):
    def __call__(self, example, ori_width, ori_height):
        annotations = example["annotations"]
        scores = annotations.get("scores")
        if scores is None:
            scores = [None] * len(annotations["boxes"])

        qa_pair = {}
        for box, label, score in zip(annotations["boxes"], annotations["labels"], scores):
            category = self.modify_cateogry_name(label)
            qa_pair.setdefault(category, []).append((box, score))

        for category, items in qa_pair.items():
            normed = []
            for box, score in items:
                norm_box = self.convert_boxes_from_absolute_to_normalized_bins(
                    [box], ori_width, ori_height
                )[0]
                normed.append((norm_box, normalize_score_token_value(score)))
            qa_pair[category] = normed

        if self.extra_categories is not None:
            positive = set(qa_pair.keys())
            for category in set(self.extra_categories) - positive:
                qa_pair[category] = None

        qa_pair = dict(sorted(qa_pair.items(), key=lambda _item: random.random()))

        question = random.choice(self.task_prompts)
        question = question.replace("[OBJ]", ", ".join(qa_pair.keys()))
        conversations = [{"from": "human", "value": f"<image>\n{question}"}]

        answers = []
        for category, items in qa_pair.items():
            if items is None:
                answers.append(
                    f"<|object_ref_start|>{category}<|object_ref_end|>"
                    f"<|box_start|>None<|box_end|>"
                )
                continue

            parts = []
            for norm_box, score_value in items:
                parts.append(f"{norm_box}<score_{score_value}>")
            answers.append(
                f"<|object_ref_start|>{category}<|object_ref_end|>"
                f"<|box_start|>{','.join(parts)}<|box_end|>"
            )

        conversations.append({"from": "gpt", "value": ", ".join(answers)})
        example["conversations"] = conversations
        return example
