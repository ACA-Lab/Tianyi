"""Generate a 97-frame SkyReels V1 Hunyuan video on MetaX C500."""

import json
from functools import wraps
from pathlib import Path

import imageio.plugins.ffmpeg  # noqa: F401 - register the export backend
import numpy as np
import torch
from diffusers.utils import export_to_video, import_utils
from huggingface_hub import snapshot_download
from transformers import utils

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal

from .attention import install_attention
from .normalization import install_normalization
from .projections import install_projections


def install_sampling(pipe):
    prepare = pipe.prepare_latents

    @wraps(prepare)
    def prepare_latents(*args, **kwargs):
        # Keep the native generator advance and use the A100 Box-Muller rounding.
        latents = prepare(*args, **kwargs)
        generator = args[7]
        values = normal(generator.initial_seed(), latents.numel())
        values[values == 0] = 0.0
        return torch.from_numpy(values).reshape_as(latents).to(latents)

    pipe.prepare_latents = prepare_latents
    frequency = torch.from_numpy(
        np.fromfile("/assets/skyreels-frequencies.f32", dtype=np.float32)
    )

    def time_embedding(layer, inputs, output):
        angles = inputs[0].cpu().float()[:, None] * frequency
        return torch.cat((angles.cos(), angles.sin()), dim=-1).to(output)

    transformer = pipe.transformer
    transformer.time_text_embed.time_proj.register_forward_hook(time_embedding)
    transformer.context_embedder.time_text_embed.time_proj.register_forward_hook(
        time_embedding
    )


def load_pipeline(config):
    # Keep the PyTorch attention path used by the one-card A100 run.
    import_utils._flash_attn_available = False
    utils.import_utils.is_flash_attn_2_available = lambda: False
    utils.is_flash_attn_2_available = utils.import_utils.is_flash_attn_2_available

    from skyreelsinfer import TaskType
    from skyreelsinfer.offload import OffloadConfig
    from skyreelsinfer.skyreels_video_infer import (
        ModelPaths,
        SkyReelsVideoSingleGpuInfer,
    )

    base = snapshot_download(**config["base"])
    worker = SkyReelsVideoSingleGpuInfer(
        task_type=TaskType.T2V,
        paths=ModelPaths(snapshot_download(**config["checkpoint"]), base, base),
        quant_model=True,
        world_size=config["world_size"],
        is_offload=True,
        offload_config=OffloadConfig(
            high_cpu_memory=config["high_cpu_memory"], parameters_level=True
        ),
        enable_cfg_parallel=True,
    )
    pipe = worker.pipe
    install_sampling(pipe)
    install_projections(pipe.transformer)
    install_normalization(pipe.transformer)
    install_attention(pipe.transformer)
    return pipe


def main():
    requests = read_requests(__doc__)
    config = json.loads(
        (
            Path(__file__).parents[3] / "models/skyreels_v1_hunyuan_t2v/config.json"
        ).read_text()
    )
    pipe = load_pipeline(config)
    for row in requests:
        generator = torch.Generator("cuda").manual_seed(row["seed"])
        frames = pipe(
            prompt=row["prompt"], generator=generator, **config["sampling"]
        ).frames[0]
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        export_to_video(frames, str(output), fps=config["fps"])


if __name__ == "__main__":
    main()
