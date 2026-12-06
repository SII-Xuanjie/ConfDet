# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# SPDX-License-Identifier: Apache-2.0
# ConfDet adaptation; see NOTICE and licenses/Apache-2.0.txt.

import importlib.util
import os
import sys
from abc import ABC, abstractmethod
from collections import defaultdict
from functools import partial
from typing import Callable, Dict, List, Optional, Tuple, TypedDict

import torch
from transformers import PreTrainedTokenizer

from ...protocol import DataProto
from .config import RewardConfig


class RewardScore(TypedDict):
    overall: float
    format: Optional[float]
    accuracy: Optional[float]


SequentialRewardFunction = Callable[[str, str], RewardScore]

BatchRewardFunction = Callable[[List[str], List[str]], List[RewardScore]]


class FunctionRewardManager(ABC):

    def __init__(self, config: RewardConfig, tokenizer: PreTrainedTokenizer):
        if config.reward_function is None:
            raise ValueError("Reward function is not provided.")

        if not os.path.exists(config.reward_function):
            raise FileNotFoundError(
                f"Reward function file {config.reward_function} not found."
            )
        spec = importlib.util.spec_from_file_location(
            "custom_reward_fn", config.reward_function
        )
        module = importlib.util.module_from_spec(spec)
        try:
            sys.modules["custom_reward_fn"] = module
            spec.loader.exec_module(module)
        except Exception as e:
            raise RuntimeError(f"Failed to load reward function: {e}")

        if not hasattr(module, config.reward_function_name):
            raise AttributeError(
                f"Module {module} does not have function {config.reward_function_name}."
            )

        reward_fn = getattr(module, config.reward_function_name)
        print(
            f"Using reward function `{config.reward_function_name}` from `{config.reward_function}`."
        )
        self.reward_fn = partial(reward_fn, **config.reward_function_kwargs)
        self.config = config
        self.tokenizer = tokenizer

    @abstractmethod
    def compute_reward(
        self, data: DataProto
    ) -> Tuple[torch.Tensor, Dict[str, List[float]]]:
        ...


class SequentialFunctionRewardManager(FunctionRewardManager):
    reward_fn: SequentialRewardFunction

    def compute_reward(
        self, data: DataProto
    ) -> Tuple[torch.Tensor, Dict[str, List[float]]]:
        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_metrics = defaultdict(list)
        response_ids = data.batch["responses"]
        response_length = data.batch["response_mask"].sum(dim=-1)
        for i in range(len(data)):
            valid_response_ids = response_ids[i][: response_length[i]]
            try:
                tokens = self.tokenizer.convert_ids_to_tokens(
                    valid_response_ids,
                    skip_special_tokens=self.config.skip_special_tokens,
                )
                tokens = [t for t in tokens if t is not None]
                response_str = self.tokenizer.convert_tokens_to_string(tokens)
                ground_truth = data.non_tensor_batch["ground_truth"][i]
                score = self.reward_fn(response_str, ground_truth)
                reward_tensor[i, response_length[i] - 1] = score["overall"]
                for key, value in score.items():
                    reward_metrics[key].append(value)
            except Exception as e:
                print(f"[reward] sequential decode fail: {e}")
                print(f"ids[:50]: {valid_response_ids[:50]}")

                continue

        return reward_tensor, reward_metrics


class BatchFunctionRewardManager(FunctionRewardManager):
    reward_fn: BatchRewardFunction

    def compute_reward(
        self, data: DataProto
    ) -> Tuple[torch.Tensor, Dict[str, List[float]]]:
        response_str, ground_truth = [], []
        response_ids = data.batch["responses"]
        response_length = data.batch["response_mask"].sum(dim=-1)
        for i in range(len(data)):
            valid_response_ids = response_ids[i][: response_length[i]]
            try:
                tokens = self.tokenizer.convert_ids_to_tokens(
                    valid_response_ids,
                    skip_special_tokens=self.config.skip_special_tokens,
                )
                tokens = [t for t in tokens if t is not None]
                response_str.append(self.tokenizer.convert_tokens_to_string(tokens))
            except Exception as e:
                print(f"[reward] batch decode fail: {e}")
                print(f"ids[:50]: {valid_response_ids[:50]}")
                response_str.append("")
            ground_truth.append(data.non_tensor_batch["ground_truth"][i])

        try:
            scores = self.reward_fn(response_str, ground_truth)
        except Exception as e:
            print(f"[reward] batch reward_fn fail: {e}")
            return (
                torch.zeros_like(data.batch["responses"], dtype=torch.float32),
                defaultdict(list),
            )

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_metrics = defaultdict(list)
        for i, score in enumerate(scores):
            reward_tensor[i, response_length[i] - 1] = score["overall"]
            for key, value in score.items():
                reward_metrics[key].append(value)

        return reward_tensor, reward_metrics
