from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.pipelines.cogvideo import pipeline_cogvideox

from tianyi.models.cogvideox_disney_4000 import infer
from tianyi.models.video_diffusion import load_cogvideox, run_cli
from tianyi.platforms.Ascend_910B.attention import fp32_attention
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise


def load_pipeline(config):
    pipe = load_cogvideox(config)
    rotary = pipe._prepare_rotary_positional_embeddings

    def position(height, width, num_frames, device):
        cos, sin = rotary(height, width, num_frames, torch.device("cpu"))
        return cos.to(device), sin.to(device)

    pipe._prepare_rotary_positional_embeddings = position
    return pipe


if __name__ == "__main__":
    use_fp32()
    config = Path(infer.__file__).with_name("config.json")
    # Only the DiT has 48 heads. Split queries while keeping all keys in each softmax.
    with (
        patch.object(pipeline_cogvideox, "randn_tensor", sfu_noise),
        fp32_attention(
            dtype=torch.bfloat16,
            heads=48,
            head_dim=64,
            query_chunk=512,
            chunk_threshold=512,
        ),
    ):
        run_cli(load_pipeline, config, device="npu:0", generator_device="npu:0")
