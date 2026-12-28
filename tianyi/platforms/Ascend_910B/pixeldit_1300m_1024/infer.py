"""Generate 1024-pixel RGB images with PixelDiT on Ascend 910B."""

from unittest.mock import patch

import torch
from pixdit_core import modules
from transformers import Gemma2Model

from tianyi.models.pixeldit_1300m_1024.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.pixeldit import attention

gemma_forward = Gemma2Model.forward


def encode(model, input_ids, attention_mask):
    # Build the causal mask before moving it to the NPU. Gemma pads on the right.
    length = attention_mask.size(1)
    causal = torch.ones(length, length, dtype=torch.bool).tril_()
    allowed = causal & attention_mask.cpu()[:, None, None, :].bool()
    mask = torch.where(allowed, 0.0, torch.finfo(torch.bfloat16).min)
    return gemma_forward(
        model, input_ids, mask.to(model.device, torch.bfloat16), use_cache=False
    )


if __name__ == "__main__":
    use_fp32()
    with (
        patch.object(Gemma2Model, "forward", encode),
        patch.object(modules, "scaled_dot_product_attention", attention),
    ):
        main(device="npu")
