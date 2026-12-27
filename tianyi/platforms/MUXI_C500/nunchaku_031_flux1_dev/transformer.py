"""FLUX double-stream and single-stream blocks for Nunchaku 0.3.1."""

import torch

from tianyi.models.nunchaku_031_flux1_dev.blocks import FluxBlocks

from . import ops


def unpack_rope(packed):
    batch, tokens, width = packed.shape
    tiles = packed.view(batch, tokens // 16, width // 8, 8, 4, 2, 2)
    tiles = tiles.permute(0, 1, 2, 5, 3, 4, 6).reshape(
        batch, tokens // 16, width // 8, 16, 8
    )
    return tiles.transpose(2, 3).reshape(batch, tokens, 64, 1, 2)


class QuantizedFluxModel:
    """Implement the Nunchaku extension interface for BF16 inference with INT4 weights."""

    def init(self, fp4, offload, bf16, device):
        if fp4 or offload or not bf16:
            raise ValueError(
                "C500 FLUX requires resident INT4 weights and BF16 activations"
            )
        self.device = torch.device("cuda", device)

    def isBF16(self):
        return True

    def reset(self):
        self.blocks = None

    def loadDict(self, state, partial):
        self.blocks = FluxBlocks(state, self.device, ops)

    def forward(
        self,
        image,
        text,
        temb,
        image_rope,
        text_rope,
        joint_rope,
        control,
        single_control,
        skip,
    ):
        if skip or control is not None or single_control is not None:
            raise ValueError("C500 FLUX supports the base text-to-image pipeline only")
        return self.blocks(
            image,
            text,
            temb,
            unpack_rope(image_rope),
            unpack_rope(text_rope),
            unpack_rope(joint_rope),
        )
