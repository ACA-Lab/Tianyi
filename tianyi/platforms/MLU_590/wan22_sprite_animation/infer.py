"""Animate a reference image with the Wan2.2 Sprite Animation adapters on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.png_video import encode_frames
from tianyi.models.wan22_sprite_animation import infer as sprite_animation
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

if __name__ == "__main__":
    run_image_workflow(
        Path(sprite_animation.__file__).resolve().parent,
        __doc__,
        image_node="97",
        prompt_node="93",
        seed_nodes=("86",),
        seed_field="noise_seed",
        save_node="120",
        copy_input=True,
        prepare_adapter=headless_server,
        server_module="tianyi.platforms.MLU_590.wan22_sprite_animation.server",
        encode=partial(encode_frames, fps=16, crf=18),
    )
