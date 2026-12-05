"""Use Torch for vision rotary on MLU; keep the native FA2 attention kernel."""

import torch


def vision_rotary(x, cos, sin):
    # Qwen supplies non-interleaved angles in FP32.
    half = cos.shape[-1]
    cos = cos[: x.shape[1]].to(x.device).contiguous()[None, :, None, :]
    sin = sin[: x.shape[1]].to(x.device).contiguous()[None, :, None, :]
    first = x[..., :half].float()
    second = x[..., half : 2 * half].float()
    result = torch.empty_like(x)
    result[..., :half] = (first * cos - second * sin).to(x.dtype)
    result[..., half : 2 * half] = (first * sin + second * cos).to(x.dtype)
    result[..., 2 * half :] = x[..., 2 * half :]
    return result


def install():
    from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as modeling

    # Both calls in the Qwen vision path use the default non-interleaved layout.
    modeling.apply_rotary_emb = vision_rotary
    rotary = modeling.Qwen2_5_VLRotaryEmbedding
    forward = rotary.forward

    def move_buffers(self, x, position_ids):
        shared = self.original_inv_freq is self.inv_freq
        self.inv_freq = self.inv_freq.to(x.device)
        self.original_inv_freq = (
            self.inv_freq if shared else self.original_inv_freq.to(x.device)
        )
        return forward(self, x, position_ids)

    rotary.forward = move_buffers
