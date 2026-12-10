"""Generate video with Zai CogVideoX-5B on MLU590."""

from pathlib import Path

import torch
from diffusers import CogVideoXPipeline

from tianyi.models.cogvideo_checkpoint import load_pipeline as load_checkpoint
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    pipe = load_checkpoint(config, pipeline_class=CogVideoXPipeline)
    prepare = pipe._prepare_rotary_positional_embeddings

    def rotary_tables(height, width, num_frames, device):
        tables = prepare(height, width, num_frames, torch.device("cpu"))
        return tuple(table.to(device) for table in tables)

    pipe._prepare_rotary_positional_embeddings = rotary_tables
    return pipe


if __name__ == "__main__":
    set_precision()
    config = Path(__file__).resolve().parents[3] / "models/zai_cogvideox_5b/config.json"
    run_cli(load_pipeline, config, offload_device="mlu:0", generator_device="mlu:0")
