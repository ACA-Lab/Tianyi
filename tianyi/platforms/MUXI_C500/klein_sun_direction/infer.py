"""Relight a scene using a light-direction sphere on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.klein_sun_direction import infer

if __name__ == "__main__":
    run_image_workflow(
        Path(infer.__file__).parent,
        __doc__,
        image_node=("167", "174"),
        prompt_node="164",
        seed_nodes=("163",),
        save_node="176",
        extra_server_args=("--disable-all-custom-nodes", "--disable-dynamic-vram"),
    )
