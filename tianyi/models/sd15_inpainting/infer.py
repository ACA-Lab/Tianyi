"""Edit a full-frame mask with Stable Diffusion 1.5 inpainting."""

from pathlib import Path

from tianyi.models.full_frame_inpainting import edit_full_frame, load_sd_inpaint_fp16
from tianyi.models.image_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        load_sd_inpaint_fp16,
        edit_full_frame,
        Path(__file__).with_name("config.json"),
        __doc__,
    )
