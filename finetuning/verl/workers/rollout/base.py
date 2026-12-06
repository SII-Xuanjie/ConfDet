# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# SPDX-License-Identifier: Apache-2.0
# ConfDet adaptation; see NOTICE and licenses/Apache-2.0.txt.

from abc import ABC, abstractmethod

from ...protocol import DataProto


__all__ = ["BaseRollout"]


class BaseRollout(ABC):
    @abstractmethod
    def generate_sequences(self, prompts: DataProto) -> DataProto:
        pass
