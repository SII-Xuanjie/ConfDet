# Evaluation

Use `run_target_format_eval_pipeline.py` for score-aware inference and COCO-style
metrics from a target-format JSONL dataset.

```bash
python evaluation/run_target_format_eval_pipeline.py \
  --model-path checkpoints/confdet \
  --input-jsonl data/target_format.jsonl \
  --dataset-name DATASET \
  --output-dir eval_runs/DATASET \
  --image-root-dir data/images \
  --categories-json data/categories.json
```

The pipeline writes prepared eval/GT JSONL files, prediction JSONL, and
`metrics.json`. Predictions are parsed from generated `<score_x>` tokens into
integer scores in `[0, 100]`.

`categories.json` is the benchmark's complete class list, such as `["car", "person"]`.
Without it, the converter uses one dataset-wide vocabulary for every image.
Negative images are retained. Image matching uses the full path; basename fallback
is available only for unique filenames.

Metrics use `pycocotools.COCOeval`, including its area-range ignore behavior and
101 recall thresholds. The default maximum is 100 detections per image/category;
use `--max-dets 1000` for experiments using that limit. The saved metrics record
this choice. Target-format annotations contain boxes only, so native crowd/ignore
and LVIS negative-category metadata are unavailable. `--eval-type lvis` is a dataset
label for COCO-style AP; it does not select the official LVIS protocol.

Scores are always divided by `--score-norm` (100 by default). Use 1 for
probability-valued predictions, including calibration output written with `prob`.

Grounding DINO baseline inference is available through
`inference_grounding_dino.py --model_path MODEL --test_jsonl_path EVAL_JSONL
--image_root_dir data/images --save_path outputs/teacher.jsonl`.
