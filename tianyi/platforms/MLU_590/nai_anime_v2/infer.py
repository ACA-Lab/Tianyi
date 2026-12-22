"""Generate images with NAI Anime V2 on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.group_norm import use_fp16_group_norm
from tianyi.platforms.MLU_590.sd15_diffusers import (
    apply_fp16_bias,
    prepare_runtime,
)

CONFIG = Path(__file__).resolve().parents[3] / "models/nai_anime_v2/config.json"


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models import nai_anime

    pipe = nai_anime.load_pipeline(config, device="mlu:0")
    use_fp16_group_norm(pipe.unet)
    use_fp16_group_norm(pipe.vae)
    return apply_fp16_bias(pipe)


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
