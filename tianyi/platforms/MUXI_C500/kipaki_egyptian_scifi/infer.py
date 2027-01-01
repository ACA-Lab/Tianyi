"""Generate images with the Kipaki embedding on MetaX C500."""

from pathlib import Path

from transformers.models.clip.modeling_clip import CLIPAttention

from tianyi.models.kipaki_egyptian_scifi import infer
from tianyi.platforms.MUXI_C500._fp16_diffusion import configure_sd21


def load_pipeline(config):
    pipe = infer.load_pipeline({**config, "base_weight_format": "bin"})
    return configure_sd21(pipe, CLIPAttention.forward)


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
