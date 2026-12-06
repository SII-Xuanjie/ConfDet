# ConfDet

**Learning Reliable Confidence for MLLM-based Detection**

This work is developed at **Shanghai Innovation Institute (上海创智学院)**,
the first completing institution for this release.

Built with Qwen.

[GitHub organization](https://github.com/sii-research) ·
[Hugging Face organization](https://huggingface.co/sii-research) ·
[Model weights](https://huggingface.co/sii-research/ConfDet)

ConfDet builds on Rex-Omni to learn explicit detection confidence through
confidence-token supervised fine-tuning (SFT), GRPO with detection and separation
rewards, and condition-aware post-hoc calibration. This repository contains the
training, inference, evaluation, and calibration implementation for the manuscript
*ConfDet: Learning Reliable Confidence for MLLM-based Detection*, submitted to
NeurIPS 2026.

## Installation

The reference environment is Linux, Python 3.10.19, PyTorch 2.7.0 with CUDA 12.8,
TorchVision 0.22.0, Transformers 4.51.3, and vLLM 0.9.1.

```bash
conda env create -f environment.yml
conda activate confdet
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
python -m pip install -r requirements/eval.txt
```

For training:

```bash
python -m pip install -r requirements/train.txt -r requirements/grpo.txt
```

FlashAttention 2.7.4.post1 requires a compatible CUDA build environment. The
Transformers inference backend also supports `attn_implementation="sdpa"`, without
FlashAttention. The paper reports training on four RTX 4090 GPUs and inference on
one RTX 4090. Memory usage depends on image resolution and generated sequence
length. The BF16 weight files alone occupy about 8.13 GB; this is not the complete
runtime memory requirement. Training and vLLM require GPUs. See
[reproduction notes](docs/reproduction.md) for environment and testing commands.

## Inference

Set `MODEL_PATH` to the downloaded model directory or its Hugging Face repository
ID after publication. Set `IMAGE_PATH` to an input image.

```bash
export MODEL_PATH=checkpoints/confdet-grpo
export IMAGE_PATH=images/example.jpg
python - <<'PY'
import os
from PIL import Image
from confdet_model import ConfDetWrapper

model = ConfDetWrapper(
    model_path=os.environ["MODEL_PATH"],
    backend="transformers",
    attn_implementation="sdpa",
)
result = model.inference(
    images=Image.open(os.environ["IMAGE_PATH"]).convert("RGB"),
    task="detection",
    categories=["person", "car"],
)
print(result)
PY
```

Boxes use image-pixel `xyxy` coordinates. Confidence is an integer in `[0, 100]`;
divide by 100 for probabilities. `<score_1>` means 1%, not 100%. Preserve special
tokens when decoding generated detection strings.

## Training data

The manuscript uses a mixture of 5,000 Objects365, 2,500 BDD100K, and 2,500
VisDrone images, with confidence pseudo labels from Grounding DINO-B. Obtain
images and annotations from their respective providers under their terms. No
images, annotations, logs, or local training records are included here.

Use JSONL records in the [data format](docs/data_format.md), then convert them:

```bash
python tools/convert_json_data_to_tsv.py \
  --json_file data/train.jsonl --image_root_path data/images \
  --save_image_tsv_path data/train.images.tsv \
  --save_ann_tsv_path data/train.annotations.tsv \
  --save_ann_lineidx_path data/train.annotations.tsv.lineidx

python tools/generate_teacher_scores.py \
  --model_path IDEA-Research/grounding-dino-base \
  --img_tsv data/train.images.tsv --ann_tsv data/train.annotations.tsv \
  --out_tsv data/teacher.annotations.tsv

python tools/assign_gt_confidence.py \
  --gt_tsv data/train.annotations.tsv --pseudo_tsv data/teacher.annotations.tsv \
  --output_tsv data/train.scored.tsv --iou_thr 0.5 --seed 42
```

The last step retains GT labels and boxes, transfers matched same-class teacher
scores, and assigns low scores to unmatched GT. See the data format documentation
for configurable matching and low-score settings. `generate_pseudo_tsv.py` is an
auxiliary Rex-Omni experiment, not the Grounding DINO teacher pipeline above.

## SFT and GRPO

Download Rex-Omni locally and initialize its confidence-token mapping without
changing the pretrained weights:

```bash
python tools/export_hf_model.py checkpoints/rex-omni checkpoints/score-init \
  --initialize-score-tokens

export MODEL_PATH=checkpoints/score-init
export IMG_TSV=data/train.images.tsv
export ANN_TSV=data/train.scored.tsv
export ANN_LINEIDX=data/train.scored.tsv.lineidx
OUTPUT_DIR=work_dirs/sft_score bash scripts/train_sft_score.sh

MODEL_PATH=work_dirs/sft_score OUTPUT_DIR=work_dirs/grpo_score \
  bash scripts/train_grpo_score.sh
```

The scripts accept environment overrides and forward additional CLI arguments.
SFT trains the language model and projector with the vision encoder frozen.
GRPO uses `finetuning/verl/configs/reward_func.py`. See
[finetuning](finetuning/README.md) for training parameters and memory options.

## Evaluation and calibration

The batch inference pipeline uses vLLM:

```bash
python -m pip install vllm==0.9.1
python evaluation/run_target_format_eval_pipeline.py \
  --model-path checkpoints/confdet-grpo \
  --input-jsonl data/eval.jsonl --dataset-name COCO \
  --output-dir eval_runs/coco --image-root-dir data/images \
  --strict-unique-basenames

python calibration/conditioned_calibration.py \
  --pred_jsonl eval_runs/coco/answer_0_-1.jsonl \
  --output_prefix eval_runs/coco/calibrated
```

The main calibrator is recovered from the original experimental implementation.
It fits on a deterministic 20% image split and evaluates on the other 80%.
Its `apply_only` mode reuses the saved model on another split. The hierarchical
calibrator is an optional variant. See [evaluation](evaluation/README.md) for
category vocabulary, official COCO annotations, score scale, and metric settings.
COCO-style evaluation on LVIS does not implement the official LVIS protocol.

## Model export

Training directories contain optimizer states and local metadata. Export only the
inference checkpoint:

```bash
python tools/export_hf_model.py "$GRPO_CHECKPOINT/actor/huggingface" \
  checkpoints/confdet-grpo
python finetuning/tools/verify_ckpt.py checkpoints/confdet-grpo
```

Set `GRPO_CHECKPOINT` to the selected training checkpoint directory. The source
must contain merged safetensors weights. For unmerged FSDP
checkpoints, use `finetuning/tools/merge_rl_checkpoints_to_hg_version.py --help`
first. The exporter requires source and destination to be on the same filesystem;
it hard-links immutable weights to avoid a second copy and independently writes
clean configuration and tokenizer files. Never edit a hard-linked weight in place.

## Tests

```bash
python -m unittest discover -s tests -v
python tests/test_training.py --checkpoint checkpoints/confdet-grpo
```

## License and attribution

The code and Rex-Omni-derived weights are available for **non-commercial research**
under [IDEA License 1.0](LICENSE). This is a research-use license, not an unrestricted
MIT/Apache license. Separately licensed third-party code retains its original
terms; the underlying Qwen model retains its
[research license](licenses/Qwen-Research.txt). See [NOTICE](NOTICE).

We acknowledge [Rex-Omni](https://github.com/IDEA-Research/Rex-Omni),
[verl](https://github.com/volcengine/verl),
[Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct), and
[Grounding DINO](https://github.com/IDEA-Research/GroundingDINO).
Use repository issues for support. [CITATION.cff](CITATION.cff) describes this
institutional software release; the manuscript title above identifies the paper.
