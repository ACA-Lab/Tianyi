"""Generate Motif-Video 2B Q5_K_M clips on MetaX C500."""

from inspect import signature
from pathlib import Path

import torch

from tianyi.models.motif_video import load_pipeline
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def load_motif(config):
    pipe = load_pipeline(config)
    prepare = pipe.prepare_latents
    parameters = signature(prepare)

    def prepare_latents(*args, **kwargs):
        generator = parameters.bind(*args, **kwargs).arguments["generator"]
        # Advance the device generator before matching the A100 first draw.
        latents = prepare(*args, **kwargs)
        values = normal(generator.initial_seed(), latents.numel())
        return (
            torch.from_numpy(values).reshape_as(latents).bfloat16().to(latents.device)
        )

    pipe.prepare_latents = prepare_latents
    return pipe


if __name__ == "__main__":
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    run_cli(
        load_motif,
        Path(__file__).resolve().parents[3]
        / "models/motif_video_2b_q5_k_m/config.json",
    )
