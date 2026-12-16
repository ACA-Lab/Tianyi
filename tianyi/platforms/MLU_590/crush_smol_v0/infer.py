"""Generate videos with Crush Smol v0 on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_pipeline(config):
    from tianyi.models.crush_smol_v0.infer import load_pipeline as load_crush

    pipe = load_crush(config, threads=4)
    prepare = pipe._prepare_rotary_positional_embeddings

    def rotary_tables(height, width, num_frames, device):
        tables = prepare(height, width, num_frames, torch.device("cpu"))
        return tuple(table.to(device) for table in tables)

    pipe._prepare_rotary_positional_embeddings = rotary_tables
    return pipe


if __name__ == "__main__":
    prepare_runtime()
    # Keep Transformers' T5LayerNorm in place of Apex's fused RMSNorm.
    sys.modules["apex.normalization"] = None
    config = Path(__file__).resolve().parents[3] / "models/crush_smol_v0/config.json"
    run_cli(load_pipeline, config, offload_device="mlu:0")
