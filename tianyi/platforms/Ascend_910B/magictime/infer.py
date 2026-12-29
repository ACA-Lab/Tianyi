"""Run MagicTime in FP32 with the training-mode Swift adapters."""

import ctypes
from functools import partial
from types import MethodType

import torch
from diffusers.models.attention import CrossAttention

from tianyi.models.magictime.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise


def attention(module, query, key, value, mask=None):
    # Keep all heads and tokens together, splitting only the batch.
    scores = query.shape[1] * key.shape[1] * module.heads
    group = max(1, min(2048, 2**27 // scores)) * module.heads
    if mask is not None or len(query) <= group:
        return CrossAttention._attention(module, query, key, value, mask)
    chunks = zip(query.split(group), key.split(group), value.split(group))
    return torch.cat([CrossAttention._attention(module, q, k, v) for q, k, v in chunks])


class MagicTime:
    def __init__(self, pipeline):
        self.pipeline = pipeline.to("npu:0")
        self.draw = ctypes.CDLL("/opt/tianyi/magictime/dropout.so").dropout
        self.draw.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_int,
        ]
        self.draw.restype = None
        for model in (pipeline.text_encoder, pipeline.unet):
            for name, layer in model.named_modules():
                if isinstance(layer, CrossAttention):
                    layer._attention = MethodType(attention, layer)
                if isinstance(layer, torch.nn.Dropout) and "lora_dropout" in name:
                    # Temporal projections flatten NCHW before transposing to tokens.
                    layer.forward = partial(
                        self.dropout, transposed=".proj_in." in name
                    )
        self.prepare_latents = pipeline.prepare_latents
        pipeline.prepare_latents = self.latents

    def dropout(self, x, *, transposed):
        mask = torch.empty(x.numel(), dtype=torch.uint8, device="cpu")
        self.draw(
            mask.data_ptr(), self.generator.initial_seed(), self.counter, x.numel()
        )
        self.counter += (x.numel() - 1) // (4 * 108 * 2048) + 1
        mask = mask.to(x.device)
        if transposed:
            batch, tokens, channels = x.shape
            mask = mask.view(batch, channels, tokens).transpose(1, 2)
        else:
            mask = mask.view_as(x)
        return (x * mask).mul_(1 / 0.95)

    def latents(
        self, batch, channels, frames, height, width, dtype, device, generator, latents
    ):
        # Positive and negative prompts consume 48 Philox blocks each.
        scale = self.pipeline.vae_scale_factor
        shape = (batch, channels, frames, height // scale, width // scale)
        noise = sfu_noise(
            shape,
            generator=self.generator,
            dtype=dtype,
            device=device,
            counter=self.counter,
        )
        self.counter += 1
        return self.prepare_latents(
            batch, channels, frames, height, width, dtype, device, generator, noise
        )

    def __call__(self, *args, **kwargs):
        self.generator = torch.Generator().manual_seed(torch.initial_seed())
        self.counter = 0
        return self.pipeline(*args, **kwargs)


if __name__ == "__main__":
    use_fp32()
    main(device="cpu", prepare_pipeline=MagicTime)
