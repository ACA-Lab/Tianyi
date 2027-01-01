"""Generate images with Segmind VegaRT on MetaX C500."""

from pathlib import Path

from tianyi.models.segmind_vega_rt import infer
from tianyi.platforms.MUXI_C500._fp16_diffusion import use_fp16_convolutions


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    use_fp16_convolutions(pipe.unet, fused_bias=True)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
