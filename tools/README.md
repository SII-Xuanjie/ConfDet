# Training data preparation

Start with the selected training images and either a COCO annotation JSON or a
target-format JSONL containing `image_name` and `annotation.boxes`. Each target box
uses pixel-space `bbox: [x0, y0, x1, y1]` and a `phrase` class name. Dataset sampling
and access terms must follow the paper and the source datasets.

```bash
python tools/convert_json_data_to_tsv.py \
  --json_file data/train.jsonl --image_root_path data/images \
  --save_image_tsv_path data/train.images.tsv \
  --save_ann_tsv_path data/train.gt.tsv \
  --save_ann_lineidx_path data/train.gt.tsv.lineidx

python tools/generate_teacher_scores.py \
  --model_path IDEA-Research/grounding-dino-base \
  --img_tsv data/train.images.tsv --ann_tsv data/train.gt.tsv \
  --out_tsv data/train.teacher.tsv

python tools/assign_gt_confidence.py \
  --gt_tsv data/train.gt.tsv --pseudo_tsv data/train.teacher.tsv \
  --output_tsv data/train.scored.tsv --iou_thr 0.5 --seed 42
```

The teacher adapter uses the original Grounding DINO inference path, with box/text
thresholds of 0.25 and multi-category prompts by default. Thresholds and query mode
are explicit CLI options. The output stores teacher confidence on a 0–100 scale.
The matching step preserves GT categories and boxes, transfers same-class teacher
scores after one-to-one IoU matching, and assigns unmatched GT scores from the
seeded 20–50 range. Use the scored TSV and its line index for SFT/GRPO data input.

`generate_pseudo_tsv.py` is an auxiliary Rex-Omni/ConfDet IoU-score experiment;
it is not the Grounding DINO teacher pipeline. `merge_gt_pseudo_tsv.py` replaces
matched GT boxes with teacher boxes and is also outside the paper's GT-preserving
pipeline. `patch_score_tokens.py` transfers only confidence-token embedding and
output-head rows between checkpoints with identical token mappings.
