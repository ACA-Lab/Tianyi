"""Run the official ImgEdit Judge with Cambricon FlashAttention."""

from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from ._judge import judge


def move_rotary_buffers(model):
    device = next(model.visual.patch_embed.parameters()).device
    vision = model.visual.rotary_pos_emb
    language = model.model.rotary_emb
    vision.inv_freq = vision.inv_freq.to(device)
    language.inv_freq = language.inv_freq.to(device)
    language.original_inv_freq = language.inv_freq


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    judge(Path("/outputs"), prepare_model=move_rotary_buffers)
