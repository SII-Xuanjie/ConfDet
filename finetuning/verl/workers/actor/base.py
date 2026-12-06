# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# SPDX-License-Identifier: Apache-2.0
# ConfDet adaptation; see NOTICE and licenses/Apache-2.0.txt.


from abc import ABC, abstractmethod
from typing import Any, Dict

import torch

from ...protocol import DataProto
from .config import ActorConfig


__all__ = ["BasePPOActor"]


class BasePPOActor(ABC):
    def __init__(self, config: ActorConfig):

        self.config = config

    @abstractmethod
    def compute_log_prob(self, data: DataProto) -> torch.Tensor:

        pass

    @abstractmethod
    def update_policy(self, data: DataProto) -> Dict[str, Any]:

        pass
