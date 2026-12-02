"""Generate videos with a-r-r-o-w/HunyuanVideo-tuxemons."""

from pathlib import Path

from diffusers.utils import export_to_video

from tianyi.models.video_diffusion import run_cli


def load_hunyuanvideo(config):
    import torch
    from diffusers import HunyuanVideoPipeline, HunyuanVideoTransformer3DModel

    transformer = HunyuanVideoTransformer3DModel.from_pretrained(
        **config["base"], subfolder="transformer", torch_dtype=torch.bfloat16
    )
    pipe = HunyuanVideoPipeline.from_pretrained(
        **config["base"], transformer=transformer, torch_dtype=torch.float16
    )
    pipe.vae.enable_tiling()
    return pipe


if __name__ == "__main__":
    run_cli(load_hunyuanvideo, Path(__file__).with_name("config.json"), export_to_video)
