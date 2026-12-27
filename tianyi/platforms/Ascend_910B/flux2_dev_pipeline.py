"""Encode prompts before moving FLUX.2 dev to the NPU."""

import torch
from accelerate import cpu_offload
from diffusers import Flux2Pipeline

from tianyi.platforms.Ascend_910B.flux2 import RotaryEmbedding


class Pipeline(Flux2Pipeline):
    @property
    def _execution_device(self):
        return torch.device("npu:0")


def stage(pipe, prompts):
    device = pipe._execution_device
    pipe.text_encoder.to(device)
    embeddings = [
        pipe.encode_prompt(
            prompt=prompt,
            device=device,
            max_sequence_length=512,
            text_encoder_out_layers=(10, 20, 30),
        )[0].cpu()
        for prompt in prompts
    ]
    pipe.text_encoder.to("cpu")
    torch.npu.empty_cache()
    pipe.vae.to(device)
    for name, child in pipe.transformer.named_children():
        if name != "single_transformer_blocks":
            child.to(device)
    blocks = pipe.transformer.single_transformer_blocks
    for block in blocks[:-16]:
        block.to(device)
    for block in blocks[-16:]:
        cpu_offload(block, execution_device=device)
    pipe.transformer.pos_embed = RotaryEmbedding(pipe.transformer.pos_embed)
    return embeddings
