# Target-Format Evaluation Workflow

This workflow is for datasets with records like:

```json
{"image_name": "image.jpg", "annotation": {"boxes": [{"bbox": [0, 0, 10, 10], "phrase": "car"}]}}
```

The maintained one-command path is:

```bash
python evaluation/run_target_format_eval_pipeline.py \
  --model-path checkpoints/confdet \
  --input-jsonl data/target_format.jsonl \
  --dataset-name DATASET \
  --output-dir eval_runs/DATASET \
  --image-root-dir data/images \
  --categories-json data/categories.json
```

Outputs:

- `prepared/eval.jsonl`
- `prepared/gt.jsonl`
- `answer_0_-1.jsonl`
- `metrics.json`

Boxes use pixel-space `[x0, y0, x1, y1]` coordinates. The evaluator first matches
full image paths and only falls back to unique basenames. Use the complete
benchmark category list for comparable detection results. See [README.md](README.md)
for score units, detection limits, and annotation-format limitations.
