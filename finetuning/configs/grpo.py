import os

from finetuning.dataset.task_fns.grounding_task_with_score import GroundingTaskWithScore
from finetuning.dataset.task_fns.task_prompts.grounding_task import (
    GROUNDING_SINGLE_REGION_STAGE_XYXY_SCORE,
)
from finetuning.verl.utils.dataset import TSVRLHFDataset


min_pixels = 16 * 28 * 28
max_pixels = 2560 * 28 * 28


grounding_data = dict(
    type=TSVRLHFDataset,
    image_tsv_file=os.environ.get("IMG_TSV", "data/train.images.tsv"),
    anno_tsv_file=os.environ.get("ANN_TSV", "data/train.annotations.tsv"),
    anno_idx_file=os.environ.get("ANN_LINEIDX", "data/train.annotations.tsv.lineidx"),
    min_pixels=min_pixels,
    max_pixels=max_pixels,
    task_fn=dict(
        type=GroundingTaskWithScore,
        task_prompts=GROUNDING_SINGLE_REGION_STAGE_XYXY_SCORE,
        image_min_pixels=min_pixels,
        image_max_pixels=max_pixels,
    ),
    dataset_name=os.environ.get("DATASET_NAME", "confdet_grounding_score"),
    reward_name="box_iou",
)

train_dataset = [grounding_data]
