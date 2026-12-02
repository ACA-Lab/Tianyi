"""Apply Qwen Edit 2511 Studio DeLight to an RGB image."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import EDIT_2511, edit_rgb, load_single

load_pipeline = partial(load_single, base=EDIT_2511)
edit = partial(
    edit_rgb,
    size=(512, 512),
    prompt_prefix="Neutral uniform lighting Preserve identity and composition ",
)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
