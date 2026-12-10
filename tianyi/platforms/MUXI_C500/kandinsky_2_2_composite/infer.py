"""Generate images with Kandinsky 2.2 Composite on MetaX C500."""

from pathlib import Path

from tianyi.models.kandinsky_2_2_composite import infer as reference
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.autoencoder import use_float32_group_norm


def load_pipeline(config):
    pipe = reference.load_pipeline(config)
    use_float32_group_norm(pipe.movq)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(reference.__file__).with_name("config.json"), __doc__)
