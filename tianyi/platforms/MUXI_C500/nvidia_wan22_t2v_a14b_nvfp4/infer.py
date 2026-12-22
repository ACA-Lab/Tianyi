"""Generate Wan2.2 videos from NVIDIA's NVFP4 weights on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.nvidia_wan22_t2v_a14b_nvfp4 import infer
from tianyi.models.video_diffusion import run_cli


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    # Match the A100 run after Diffusers keeps time embeddings and norms in FP32.
    pipe.transformer.to(dtype=torch.bfloat16)
    pipe.transformer_2.to(dtype=torch.bfloat16)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"))
