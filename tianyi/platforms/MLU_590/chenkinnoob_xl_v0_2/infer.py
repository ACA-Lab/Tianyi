"""Generate images with ChenkinNoob XL v0.2 on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.group_norm import use_fp16_layer_norm
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sdxl_philox import generate

CONFIG = Path(__file__).resolve().parents[3] / "models/chenkinnoob_xl_v0_2/config.json"


def load_pipeline(config):
    sys.modules.update(apex=None, bitsandbytes=None)
    prepare_runtime()
    from huggingface_hub import snapshot_download

    from tianyi.models.stable_diffusion_xl import BASE_CONFIG
    from tianyi.models.stable_diffusion_xl import load_pipeline as load_sdxl

    # The single-file checkpoint already contains both text encoders.
    base = {**BASE_CONFIG}
    base["allow_patterns"] = [
        name for name in base["allow_patterns"] if not name.endswith(".safetensors")
    ]
    base_config = snapshot_download(**base)
    pipe = load_sdxl(config, device="mlu:0", single_file_config=base_config)
    use_fp16_layer_norm(pipe.unet, pipe.text_encoder, pipe.text_encoder_2)
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        generate=partial(generate, positive_zero=True),
        sampling_overrides={"generator_device": "mlu:0"},
    )
