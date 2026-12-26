"""Animate an image with Remade Matrix Shot on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.png_video import encode_frames
from tianyi.models.remade_matrix_shot import infer
from tianyi.models.remade_wan_i2v import load_workflow


def load_matrix_shot(config):
    family, graph = load_workflow(config)
    family["custom_nodes"] = str(Path(__file__).with_name("nodes"))
    return family, graph


if __name__ == "__main__":
    run_image_workflow(
        Path(infer.__file__).parent,
        __doc__,
        load_workflow=load_matrix_shot,
        image_node="9",
        prompt_node="5",
        copy_input=True,
        seed_nodes=("12",),
        seed_field="seed",
        save_node="14",
        encode=partial(
            encode_frames,
            ffmpeg="/opt/tianyi/vace-preview/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2",
        ),
        server_args=[
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-dynamic-vram",
            "--lowvram",
            "--disable-async-offload",
            "--reserve-vram",
            "8",
        ],
    )
