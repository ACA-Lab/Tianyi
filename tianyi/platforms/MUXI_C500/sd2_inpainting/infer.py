"""Edit a full-frame mask with Stable Diffusion 2 on MetaX C500."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.sd2_inpainting import infer


def load_pipeline(config):
    pipe = infer.load_sd_inpaint_fp16(config)
    pipe.text_encoder.set_attn_implementation("eager")
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        infer.edit_full_frame,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
