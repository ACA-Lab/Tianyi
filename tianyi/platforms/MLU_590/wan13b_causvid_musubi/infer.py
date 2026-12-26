"""Generate a four-step Wan 1.3B video with the Musubi CausVid adapter."""

from pathlib import Path
from unittest.mock import patch

from tianyi.models.video_diffusion import run_cli, write_rounded_video
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.wan_modelopt import solve_coefficients

from .encoder import configure_block
from .ops import attention
from .transformer import configure_transformer


def load_pipeline(config):
    from tianyi.models.wan13b_causvid_musubi.infer import load_pipeline as load_wan

    pipe = load_wan(config)
    configure_transformer(pipe.transformer)
    for block in pipe.text_encoder.encoder.block:
        configure_block(block)
    scheduler = pipe.scheduler
    scheduler.multistep_uni_c_bh_update = patch(
        "torch.linalg.solve", solve_coefficients
    )(scheduler.multistep_uni_c_bh_update)
    return pipe


if __name__ == "__main__":
    prepare_runtime()
    model = Path(__file__).resolve().parents[3] / "models/wan13b_causvid_musubi"
    with patch(
        "diffusers.models.transformers.transformer_wan.dispatch_attention_fn", attention
    ):
        run_cli(
            load_pipeline,
            model / "config.json",
            offload_device="mlu:0",
            save_video=write_rounded_video,
        )
