"""Generate videos with the SkyReels-V2 I2V 540P Q3_K_S ComfyUI workflow."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.ltxv_webp import encode_webp_h264

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="11",
        prompt_node="4",
        copy_input=True,
        seed_nodes=("8",),
        seed_field="seed",
        save_node="10",
        encode=partial(encode_webp_h264, fps=24, preset="fast", faststart=True),
    )
