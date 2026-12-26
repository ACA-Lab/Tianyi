"""Generate 40 frames at 720p with Allegro on MLU590."""

from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.allegro.infer import rotary_embeddings
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

CONFIG = Path(__file__).resolve().parents[3] / "models/allegro_t2v_40x720p/config.json"


def load_pipeline(config):
    from tianyi.models.allegro_video import load_pipeline as load_allegro
    from tianyi.platforms.MLU_590.t5_bf16 import install

    pipe = load_allegro(config)
    torch.set_num_threads(4)
    install(pipe.text_encoder)
    return pipe


if __name__ == "__main__":
    prepare_runtime()
    from diffusers.pipelines.allegro import pipeline_allegro

    with patch.object(
        pipeline_allegro, "get_3d_rotary_pos_embed_allegro", rotary_embeddings
    ):
        run_cli(
            load_pipeline,
            CONFIG,
            offload_device="mlu:0",
            inference_context=torch.no_grad,
        )
