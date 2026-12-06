#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

: "${MODEL_PATH:?Set MODEL_PATH to the SFT checkpoint used to initialize GRPO.}"
: "${IMG_TSV:?Set IMG_TSV to the training image TSV.}"
: "${ANN_TSV:?Set ANN_TSV to the score-augmented annotation TSV.}"
: "${ANN_LINEIDX:?Set ANN_LINEIDX to the annotation lineidx file.}"

OUTPUT_DIR="${OUTPUT_DIR:-work_dirs/grpo_score}"
EXP_NAME="${EXP_NAME:-confdet_grpo_score}"

export PYTHONUNBUFFERED=1
export RAY_ADDRESS="${RAY_ADDRESS:-}"
export RAY_CLIENT_MODE="${RAY_CLIENT_MODE:-}"
export VLLM_USE_RAY_COMPILED_DAG="${VLLM_USE_RAY_COMPILED_DAG:-0}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
export CONFDET_IOU_THRESHOLD="${CONFDET_IOU_THRESHOLD:-0.5}"
export CONFDET_DEFAULT_SCORE="${CONFDET_DEFAULT_SCORE:-0.5}"
export CONFDET_SEP_LAMBDA="${CONFDET_SEP_LAMBDA:-0.2}"

cd "${ROOT_DIR}"
mkdir -p "${OUTPUT_DIR}"

python -m finetuning.verl.trainer.main \
  config=finetuning/verl/configs/config.yaml \
  data.config_path=finetuning/configs/grpo.py \
  data.format_prompt=finetuning/verl/configs/r1v_format.jinja \
  worker.actor.model.model_path="${MODEL_PATH}" \
  worker.actor.model.tokenizer_path="${MODEL_PATH}" \
  worker.actor.model.trust_remote_code=true \
  worker.reward.reward_function=finetuning/verl/configs/reward_func.py:compute_score \
  trainer.experiment_name="${EXP_NAME}" \
  trainer.n_gpus_per_node="${GPUS_PER_NODE:-4}" \
  worker.actor.global_batch_size="${ACTOR_GLOBAL_BATCH_SIZE:-32}" \
  data.rollout_batch_size="${ROLLOUT_BATCH_SIZE:-32}" \
  worker.actor.micro_batch_size_per_device_for_update="${UPDATE_MICRO_BATCH_SIZE:-2}" \
  worker.actor.micro_batch_size_per_device_for_experience="${EXPERIENCE_MICRO_BATCH_SIZE:-4}" \
  worker.rollout.n="${ROLLOUT_N:-16}" \
  trainer.max_steps="${MAX_STEPS:-500}" \
  trainer.save_checkpoint_path="${OUTPUT_DIR}" \
  trainer.save_freq="${SAVE_FREQ:-100}" \
  "$@"
