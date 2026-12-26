"""Animate an image with Remade Robot Face Reveal on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.png_video import encode_frames
from tianyi.models.remade_robot_face_reveal import infer
from tianyi.models.remade_wan_i2v import load_workflow


def load_robot_face(config):
    family, graph = load_workflow(config)
    family["custom_nodes"] = str(Path(__file__).with_name("nodes"))
    graph["2"]["class_type"] = "WanFP8LoRALoader"
    return family, graph


if __name__ == "__main__":
    run_image_workflow(
        Path(infer.__file__).parent,
        __doc__,
        load_workflow=load_robot_face,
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
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-cuda-malloc",
            "--fp16-unet",
            "--bf16-vae",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "wan_fp8.py",
        ),
    )
