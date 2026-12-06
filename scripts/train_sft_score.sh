#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

: "${MODEL_PATH:?Set MODEL_PATH to the base MLLM checkpoint or HF repo id.}"
: "${IMG_TSV:?Set IMG_TSV to the training image TSV.}"
: "${ANN_TSV:?Set ANN_TSV to the score-augmented annotation TSV.}"
: "${ANN_LINEIDX:?Set ANN_LINEIDX to the annotation lineidx file.}"

OUTPUT_DIR="${OUTPUT_DIR:-work_dirs/sft_score}"
NNODES="${NNODES:-1}"
GPUS_PER_NODE="${GPUS_PER_NODE:-4}"
MASTER_ADDR="${MASTER_ADDR:-localhost}"
MASTER_PORT="${MASTER_PORT:-29500}"
NODE_RANK="${NODE_RANK:-0}"
RUN_NAME="${RUN_NAME:-confdet_sft_score}"

cd "${ROOT_DIR}"

torchrun \
  --nnodes="${NNODES}" \
  --nproc_per_node="${GPUS_PER_NODE}" \
  --node_rank="${NODE_RANK}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  --module finetuning.train_score \
  --config finetuning/configs/sft_score.py \
  --data_flatten False \
  --tune_mm_vision False \
  --tune_mm_mlp True \
  --tune_mm_llm True \
  --bf16 \
  --output_dir "${OUTPUT_DIR}" \
  --num_train_epochs "${NUM_TRAIN_EPOCHS:-1}" \
  --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE:-8}" \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS:-8}" \
  --eval_strategy "no" \
  --save_strategy "steps" \
  --save_steps "${SAVE_STEPS:-100}" \
  --save_total_limit "${SAVE_TOTAL_LIMIT:-5}" \
  --learning_rate "${LEARNING_RATE:-2e-5}" \
  --mm_projector_lr "${MM_PROJECTOR_LR:-2e-5}" \
  --vision_tower_lr "${VISION_TOWER_LR:-2e-6}" \
  --optim adamw_torch \
  --warmup_ratio "${WARMUP_RATIO:-0.03}" \
  --weight_decay "${WEIGHT_DECAY:-0.01}" \
  --max_grad_norm "${MAX_GRAD_NORM:-1}" \
  --lr_scheduler_type "cosine" \
  --logging_steps "${LOGGING_STEPS:-10}" \
  --model_max_length "${MODEL_MAX_LENGTH:-4096}" \
  --dataloader_num_workers "${DATALOADER_NUM_WORKERS:-4}" \
  --report_to none \
  --run_name "${RUN_NAME}" \
  "$@"
