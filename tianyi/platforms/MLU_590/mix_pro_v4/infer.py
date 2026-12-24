"""Run both MIX-Pro V4 passes on MLU590."""

from pathlib import Path
from unittest.mock import patch

from torch.nn import functional

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sd_fp16 import separate_linear_bias
from tianyi.platforms.MLU_590.wan_sdpa import query_chunked_sdpa


def load_model(config):
    from tianyi.models.mix_pro_v4.infer import load_model as load_mix

    pipe, upscaler, refine = load_mix(config, device="mlu:0")
    # Both passes use the same UNet. Round the FP16 projection before adding bias.
    separate_linear_bias(pipe.unet)
    return pipe, upscaler, refine


def main():
    prepare_runtime()
    from tianyi.models.mix_pro_v4 import infer

    with patch.object(functional, "scaled_dot_product_attention", query_chunked_sdpa):
        run_cli(
            load_model,
            Path(infer.__file__).with_name("config.json"),
            __doc__,
            generate=infer.generate,
        )


if __name__ == "__main__":
    main()
