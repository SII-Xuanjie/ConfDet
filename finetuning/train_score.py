import json
import logging
import os
import pathlib
import os.path as osp

import torch
import torch.nn.functional as F
import transformers
from mmengine.config import Config
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, Trainer

from finetuning.engine.argument import DataArguments, ModelArguments, TrainingArguments
from finetuning.engine.registry import BUILDER
from finetuning.engine.trainer import replace_qwen2_vl_attention_class
from finetuning.engine.utils import is_main_process, setup_logger_and_init_log
from finetuning.utils.constants import IGNORE_INDEX

local_rank = None


def rank0_print(*args):
    if local_rank == 0:
        print(*args)


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):

    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)


def set_model(model_args, model):
    if model_args.tune_mm_vision:
        for n, p in model.visual.named_parameters():
            p.requires_grad = True
    else:
        for n, p in model.visual.named_parameters():
            p.requires_grad = False

    if model_args.tune_mm_mlp:
        for n, p in model.visual.merger.named_parameters():
            p.requires_grad = True
    else:
        for n, p in model.visual.merger.named_parameters():
            p.requires_grad = False

    if model_args.tune_mm_llm:
        for n, p in model.model.named_parameters():
            p.requires_grad = True
        model.lm_head.requires_grad_(True)
    else:
        for n, p in model.model.named_parameters():
            p.requires_grad = False
        model.lm_head.requires_grad_(False)


def validate_detection_tokens(tokenizer, vocab_size):
    tokens = [f"<{i}>" for i in range(1000)] + [f"<score_{i}>" for i in range(101)]
    ids = []
    for token in tokens:
        token_id = tokenizer.convert_tokens_to_ids(token)
        if (
            token_id is None
            or token_id == tokenizer.unk_token_id
            or token_id >= vocab_size
            or tokenizer.encode(token, add_special_tokens=False) != [token_id]
        ):
            raise ValueError(
                f"Missing or invalid atomic token {token}. Use a Rex-Omni checkpoint "
                "with the ConfDet confidence-token mapping prepared before training."
            )
        ids.append(token_id)
    if len(set(ids)) != len(ids):
        raise ValueError("Detection and confidence tokens must have distinct IDs.")
    return ids[1000:]


class ScoreTrainer(Trainer):
    def __init__(self, *args, score_ids=None, score_weight=1, **kwargs):
        super().__init__(*args, **kwargs)
        self.score_ids = set(score_ids or [])
        self.score_weight = score_weight

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss_flat = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="none",
            ignore_index=IGNORE_INDEX,
        )
        shift_labels_flat = shift_labels.view(-1)
        weights = torch.ones_like(loss_flat)
        if self.score_ids:
            score_mask = torch.zeros_like(shift_labels_flat, dtype=torch.bool)
            for tid in self.score_ids:
                score_mask |= (shift_labels_flat == tid)
            weights = weights + score_mask.float() * (self.score_weight - 1.0)

        valid_mask = (shift_labels_flat != IGNORE_INDEX).float()
        loss = (loss_flat * weights * valid_mask).sum() / valid_mask.sum()
        return (loss, outputs) if return_outputs else loss


def train(attn_implementation="flash_attention_2"):


    if is_main_process():
        print(f">>>>>>> Step1: Parse Args <<<<<<<")
    global local_rank

    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments)
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    cfg = Config.fromfile(training_args.config)


    cfg_dict = cfg._cfg_dict
    for key, value in cfg_dict.items():
        if hasattr(model_args, key):
            setattr(model_args, key, value)
        elif hasattr(data_args, key):
            setattr(data_args, key, value)
    if training_args.output_dir is None:
        training_args.output_dir = osp.join(
            "./work_dirs", osp.splitext(osp.basename(training_args.config))[0]
        )

    for k, v in training_args.__dict__.items():
        if v is not None:
            cfg[k] = v

    local_rank = training_args.local_rank
    os.makedirs(training_args.output_dir, exist_ok=True)
    if is_main_process():
        logger = setup_logger_and_init_log(training_args.output_dir, local_rank)


    if is_main_process():
        print(f">>>>>>> Step2: build model <<<<<<<")


    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        attn_implementation=attn_implementation,
        torch_dtype=(torch.bfloat16 if training_args.bf16 else None),
    )

    processor = AutoProcessor.from_pretrained(
        model_args.model_name_or_path,
        use_fast=False,
    )
    data_args.image_processor = processor.image_processor
    data_args.model_type = "qwen2.5vl"

    if data_args.data_flatten:
        replace_qwen2_vl_attention_class()
    model.config.use_cache = False

    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:

            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)

            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
    )
    score_ids = validate_detection_tokens(tokenizer, model.config.vocab_size)
    processor.tokenizer = tokenizer
    set_model(model_args, model)


    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if is_main_process():
        logger.info("number of training params:" + str(n_parameters))
        logger.info(
            "Training params:\n"
            + json.dumps(
                {n: p.numel() for n, p in model.named_parameters() if p.requires_grad},
                indent=2,
            )
        )

        logger.info("Model structure:")
        logger.info(model)


    if is_main_process():
        print(f">>>>>>> Step3: build dataset <<<<<<<")

    cfg.train_dataset.data_args = data_args
    cfg.train_dataset.tokenizer = tokenizer
    cfg.data_collator.tokenizer = tokenizer
    train_dataset = BUILDER.build(cfg.train_dataset)

    if is_main_process():
        logger.info("Training dataset size: " + str(len(train_dataset)))
    eval_dataset = None
    data_collator = BUILDER.build(cfg.data_collator)
    data_module = dict(
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )


    if is_main_process():
        print(f">>>>>>> Step4: Start Training <<<<<<<")

    trainer = ScoreTrainer(
        model=model,
        processing_class=processor,
        args=training_args,
        score_ids=score_ids,
        score_weight=1,
        **data_module,
    )

    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        logging.info("checkpoint found, resume training")
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    trainer.save_state()
    if training_args.should_save:
        processor.save_pretrained(training_args.output_dir)

    model.config.use_cache = True

    safe_save_model_for_hf_trainer(trainer=trainer, output_dir=training_args.output_dir)


if __name__ == "__main__":
    train(attn_implementation="flash_attention_2")
