"""Generate cereal-box illustrations on MetaX C500."""

from pathlib import Path

from tianyi.models.super_cereal_sdxl import infer
from tianyi.platforms.MUXI_C500._fp32_conv2d import use_fp32_downsample


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    use_fp32_downsample(pipe.unet)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
