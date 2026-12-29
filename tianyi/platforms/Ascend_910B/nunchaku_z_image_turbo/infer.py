"""Run the Nunchaku INT4 Z-Image-Turbo checkpoint on Ascend 910B."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.models.transformers.transformer_z_image import ZImageTransformer2DModel
from nunchaku.models.transformers import transformer_zimage as zimage

from tianyi.models.nunchaku_z_image_turbo import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise
from tianyi.platforms.Ascend_910B.nunchaku_qwen_image_edit.int4 import (
    prepare_transformer,
)


class QKVProjection(torch.nn.Module):
    def __init__(self, qkv, norm_q, norm_k):
        super().__init__()
        self.qkv = qkv
        self.norm_q = norm_q
        self.norm_k = norm_k

    def forward(self, hidden_states, freqs_cis):
        query, key, value = self.qkv(hidden_states).chunk(3, dim=-1)
        cos, sin = freqs_cis.unsqueeze(2).unbind(-1)

        def rotate(x, norm):
            heads = x.unflatten(-1, (-1, norm.weight.numel())).float()
            scale = torch.rsqrt(heads.square().mean(-1, keepdim=True) + 1e-6)
            heads = heads * (scale * norm.weight.float())
            real, imag = heads.unflatten(-1, (-1, 2)).unbind(-1)
            pair = real * cos - imag * sin, real * sin + imag * cos
            return torch.stack(pair, dim=-1).bfloat16().flatten(-3)

        return torch.cat(
            (rotate(query, self.norm_q), rotate(key, self.norm_k), value), dim=-1
        )


class ZImageTransformer(zimage.NunchakuZImageTransformer2DModel):
    # Keep the real RoPE pairs from Diffusers instead of packing them for CUDA.
    forward = ZImageTransformer2DModel.forward


def load_transformer(path, *, torch_dtype):
    with (
        patch.object(zimage, "get_precision", return_value="int4"),
        patch.object(zimage, "NunchakuZImageFusedModule", QKVProjection),
    ):
        transformer = ZImageTransformer.from_pretrained(path, torch_dtype=torch_dtype)
    prepare_transformer(transformer, low_rank_dtype=torch.bfloat16)
    return transformer


@torch.inference_mode()
def generate(pipe, prompt, *, seed, generator_device, **sampling):
    shape = (1, 16, sampling["height"] // 8, sampling["width"] // 8)
    latents = sfu_noise(
        shape,
        generator=torch.Generator().manual_seed(seed),
        device="npu:0",
        dtype=torch.float32,
    )
    return pipe(prompt=prompt, latents=latents, **sampling).images[0]


if __name__ == "__main__":
    use_fp32()
    torch.set_num_threads(4)
    loader = partial(
        infer.load_pipeline, load_transformer=load_transformer, device="npu:0"
    )
    run_cli(
        loader,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
