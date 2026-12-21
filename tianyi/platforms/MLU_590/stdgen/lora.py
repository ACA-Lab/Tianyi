# Copyright (c) 2023, Zexin He
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import torch
import torch.nn as nn


class LoRAMultiheadAttention(nn.MultiheadAttention):
    """Merge the S-LRM LoRA weights when switching to evaluation."""

    def __init__(
        self,
        embed_dim,
        num_heads,
        r=0,
        lora_alpha=1,
        enable_lora=("q", "k", "v", "o"),
        **kwargs,
    ):
        super().__init__(embed_dim, num_heads, **kwargs)
        self.r = r
        self.scaling = lora_alpha / r if r > 0 else 0.0
        self.merged = False
        self._lora_targets = []
        if r <= 0:
            return

        if "o" in enable_lora:
            self._register_lora("out_proj.weight", "o")
        if self._qkv_same_embed_dim:
            names = "".join(name for name in ("q", "k", "v") if name in enable_lora)
            if names:
                self._register_lora("in_proj_weight", names)
        else:
            for name in ("q", "k", "v"):
                if name in enable_lora:
                    self._register_lora(f"{name}_proj_weight", name)

    def _resolve(self, path):
        obj = self
        for part in path.split("."):
            obj = getattr(obj, part)
        return obj

    def _register_lora(self, weight_path, prefix):
        weight = self._resolve(weight_path)
        self.register_parameter(
            f"{prefix}_lora_A",
            nn.Parameter(weight.new_zeros((self.r, weight.shape[1]))),
        )
        self.register_parameter(
            f"{prefix}_lora_B",
            nn.Parameter(weight.new_zeros((weight.shape[0], self.r))),
        )
        weight.requires_grad = False
        self._lora_targets.append((weight_path, prefix))

    def _apply_lora(self, sign):
        with torch.no_grad():
            for weight_path, prefix in self._lora_targets:
                weight = self._resolve(weight_path)
                a = getattr(self, f"{prefix}_lora_A")
                b = getattr(self, f"{prefix}_lora_B")
                weight.add_(b @ a, alpha=sign * self.scaling)

    def train(self, mode=True):
        super().train(mode)
        if mode and self.merged:
            self._apply_lora(-1.0)
            self.merged = False
        elif not mode and not self.merged and self.r > 0:
            self._apply_lora(1.0)
            self.merged = True
        return self
