"""Edit a source image with Glass Prism Kontext LoRA on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.glass_prism_kontext_lora import infer
from tianyi.platforms.MUXI_C500.kontext_vae import use_chunked_encoder_attention


def load_pipeline(config):
    pipe, prefix = infer.load_then_offload(config)
    use_chunked_encoder_attention(pipe.vae)
    return pipe, prefix


if __name__ == "__main__":
    infer.run_cli(
        load_pipeline,
        partial(infer.edit, prepare_image=None, generator_device="cpu"),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
