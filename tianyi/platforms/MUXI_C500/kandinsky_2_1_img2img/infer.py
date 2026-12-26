"""Edit an image with Kandinsky 2.1 on MetaX C500."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.kandinsky_2_1_img2img import infer
from tianyi.platforms.MUXI_C500.autoencoder import use_float32_group_norm


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    use_float32_group_norm(pipe.movq)
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
