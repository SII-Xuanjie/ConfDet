# Reproduction

## Environment

The reference environment uses Linux and Python 3.10.19 with these versions:

| Package | Version |
| --- | --- |
| torch / torchvision | 2.7.0+cu128 / 0.22.0+cu128 |
| transformers / tokenizers | 4.51.3 / 0.21.4 |
| accelerate | 1.10.1 |
| vllm / flash-attn | 0.9.1 / 2.7.4.post1 |
| numpy / scipy | 1.26.4 / 1.15.3 |
| pycocotools | 2.0.10 |
| mmengine | 0.10.7 |
| tensordict / torchdata | 0.10.0 / 0.11.0 |

Create the `confdet` environment using the root README. Install the PyTorch CUDA
wheel before the training requirements. FlashAttention needs a compatible CUDA
build environment. Transformers inference can use SDPA instead.

## Workflow

1. Prepare the source datasets in the target JSONL format described in
   [data_format.md](data_format.md), then convert to image and annotation TSVs.
2. Generate Grounding DINO teacher scores and transfer same-class matched scores
   to GT boxes using `tools/assign_gt_confidence.py`.
3. Initialize confidence tokens with `tools/export_hf_model.py
   --initialize-score-tokens`, then run SFT and GRPO through the root scripts.
4. Run the evaluation pipeline with a fixed dataset category vocabulary.
5. Fit condition-aware Beta calibration with
   `calibration/conditioned_calibration.py`. It uses a deterministic 20%/80%
   image split (seed 42), fits on the 20%, and saves predictions for the 80%.

The main calibrator uses predicted box size, prediction count, and a
category-ambiguity prior learned from the calibration split. Save its `.model.json`
file and use `--mode apply_only --model_json MODEL` to apply it to other images.
The hierarchical calibrator is available as a separate variant.

For AP on the calibrated evaluation split, use the same images for predictions
and GT. The calibrated JSONL contains both:

```bash
python evaluation/ms_coco_style2_coco_metrics.py \
  --pred_jsonl eval_runs/coco/calibrated.jsonl \
  --gt_jsonl eval_runs/coco/calibrated.jsonl \
  --save_json eval_runs/coco/calibrated_metrics.json
```

Use `--score_norm 1` if predictions were written with `--output_score_scale prob`;
the default score scale is 100. Raw AP and calibrated ECE/MCE can also be reported
separately.

## Validation

```bash
python -m unittest discover -s tests -v
python tests/test_training.py --checkpoint checkpoints/confdet-grpo
python finetuning/tools/verify_ckpt.py checkpoints/confdet-grpo
```

The tests cover token-ID preservation, confidence scaling, reward boundary cases,
TSV/collator data handling, COCO metrics, held-out calibration, and teacher-score
transfer. Checkpoint verification checks weight shapes, tokenizer IDs, and the
multimodal chat template.
