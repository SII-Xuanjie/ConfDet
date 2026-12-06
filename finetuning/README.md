# Finetuning

The maintained training entry points are the root scripts:

```bash
bash scripts/train_sft_score.sh
bash scripts/train_grpo_score.sh
```

Both scripts read `MODEL_PATH`, `IMG_TSV`, `ANN_TSV`, and `ANN_LINEIDX` from the
environment. The SFT stage trains the model to emit `<score_0>` through
`<score_100>` after each generated box. The GRPO stage optimizes confidence with
`finetuning/verl/configs/reward_func.py`.

Run the scripts from the repository root. Paths are relative to that root.
The SFT checkpoint must already contain the Rex-Omni coordinate tokens and the
101 atomic confidence tokens; training validates this mapping without resizing
the model vocabulary. Scores in annotation TSV files are integers in `[0, 100]`.
SFT saves the processor, tokenizer, and chat template alongside each checkpoint.

The GRPO script uses `ROLLOUT_N=16` by default. Environment variables override
the training settings; both scripts also forward additional command-line arguments.

SFT accepts the supplied ZeRO-3 configuration and gradient checkpointing to
reduce memory use:

```bash
bash scripts/train_sft_score.sh --deepspeed finetuning/scripts/zero3.json --gradient_checkpointing True
```

Run CPU checks with `python -m unittest discover -s tests -p test_training.py`.
To include synthetic TSV processing with a local checkpoint's tokenizer and
processor, run `PYTHONPATH=. python tests/test_training.py --checkpoint checkpoints/model`.

The reward uses the original same-class best-IoU precision/recall F1 and adds
`CONFDET_SEP_LAMBDA` (default `0.2`) times the confidence separation term.
Separation uses greedy one-to-one matches at `CONFDET_IOU_THRESHOLD` (default
`0.5`), with `CONFDET_DEFAULT_SCORE=0.5` for boxes without confidence tokens.

Download model weights separately and prepare datasets as described in the root README.
