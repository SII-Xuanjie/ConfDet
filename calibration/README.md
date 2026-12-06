# Calibration

The paper entry point is `conditioned_calibration.py`, adapted from the original
direct condition-aware Beta calibration experiment. It fits on 20% of images and
reports ECE/MCE on the remaining 80%, using seed 42 and a deterministic image-key
hash ordering. Keep image identifiers stable when comparing methods.

```bash
python calibration/conditioned_calibration.py \
  --pred_jsonl outputs/validation.jsonl \
  --output_prefix outputs/calibration

python calibration/conditioned_calibration.py \
  --mode apply_only \
  --pred_jsonl outputs/test.jsonl \
  --model_json outputs/calibration.model.json \
  --output_prefix outputs/test_calibrated

python evaluation/ms_coco_style2_coco_metrics.py \
  --pred_jsonl outputs/calibration.jsonl \
  --gt_jsonl outputs/calibration.jsonl \
  --save_json outputs/calibration_ap.json
```

Each prediction record has `image_path`, `extracted_predictions`, and a `gt`
dictionary for fitting/evaluation. Empty GT dictionaries represent negative images.
Scores use 0–100 by default; set `--score_norm 1` for probability inputs. Outputs
keep the input scale unless `--output_score_scale prob` is selected. Evaluate those
probability outputs with score normalization 1.

Conditions use predicted box size, predicted instance count, and a class ambiguity
prior learned exclusively from calibration images. Beta parameters are fit directly
for each condition; unfitted or single-label conditions use the identity mapping.
The fitted model stores the prior and hashed calibration image identifiers, and
`apply_only` rejects overlap with these identifiers. It needs no test labels to
transform scores; labels are used only to calculate optional evaluation metrics.

`hierarchical_conditioned_calibration.py` is a separate experimental variant with
group backoff. Its default `split` mode also evaluates held-out images. Its explicit
`fit_apply` mode reports calibration-set diagnostics, which must not be reported as
held-out performance. `conditional_shift_analysis.py` analyzes conditional error.
