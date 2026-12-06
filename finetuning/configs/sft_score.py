import os

from finetuning.dataset import (
    ConcatDataset,
    DataCollatorForSupervisedDataset,
    GroundingTSVDataset,
)
from finetuning.dataset.task_fns.grounding_task_with_score import GroundingTaskWithScore
from finetuning.dataset.task_fns.task_prompts.grounding_task import (
    GROUNDING_SINGLE_REGION_STAGE_XYXY_SCORE,
)


min_pixels = 16 * 28 * 28
max_pixels = 2560 * 28 * 28
model_name_or_path = os.environ.get("MODEL_PATH", "checkpoints/base")


grounding_data = dict(
    type=GroundingTSVDataset,
    img_tsv_file=os.environ.get("IMG_TSV", "data/train.images.tsv"),
    ann_tsv_file=os.environ.get("ANN_TSV", "data/train.annotations.tsv"),
    ann_lineidx_file=os.environ.get(
        "ANN_LINEIDX", "data/train.annotations.tsv.lineidx"
    ),
    image_min_pixels=min_pixels,
    image_max_pixels=max_pixels,
    task_fn=dict(
        type=GroundingTaskWithScore,
        task_prompts=GROUNDING_SINGLE_REGION_STAGE_XYXY_SCORE,
        image_min_pixels=min_pixels,
        image_max_pixels=max_pixels,
    ),
    dataset_name=os.environ.get("DATASET_NAME", "confdet_grounding_score"),
)

train_dataset = dict(
    type=ConcatDataset,
    datasets=[grounding_data],
)

data_collator = dict(type=DataCollatorForSupervisedDataset)
