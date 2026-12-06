# Data Format

## Training JSONL

Each line contains one image and score-augmented grounding annotations:

```json
{"image_name": "images/000001.jpg", "annotation": {"boxes": [{"bbox": [10, 20, 100, 200], "phrase": "car", "score": 87}]}}
```

`bbox` is absolute `xyxy`. `score` is an integer in `[0, 100]` and is serialized
as `<score_x>` during SFT and GRPO prompt construction.

## TSV Conversion

`tools/convert_json_data_to_tsv.py` writes:

- `*.images.tsv`: byte offset and base64-encoded JPEG image.
- `*.annotations.tsv`: image offset and annotation JSON.
- `*.annotations.tsv.lineidx`: byte offsets for annotation random access.

## Evaluation JSONL

```json
{"image_name": "images/000001.jpg", "annotation": {"boxes": [{"bbox": [10, 20, 100, 200], "phrase": "car"}]}}
```

The evaluation preparer converts this into the inference JSONL and GT JSONL used
by the score-aware inference and metric scripts.
