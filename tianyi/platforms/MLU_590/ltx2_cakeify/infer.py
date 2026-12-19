"""Generate a Cakeify video from a photograph on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server


def prepare(work, config):
    prepare_native_server(work, config)
    (work / "custom_nodes/LTXVideo").symlink_to(
        "/opt/ComfyUI-LTX/custom_nodes/LTXVideo"
    )
    config["server_args"].extend(
        (
            "--disable-dynamic-vram",
            "--use-pytorch-cross-attention",
            "--async-offload",
            "2",
        )
    )


if __name__ == "__main__":
    run_image_to_video(
        Path(__file__).resolve().parents[3] / "models/ltx2_cakeify",
        __doc__,
        image_node="24",
        prompt_node="5",
        prepare_adapter=prepare,
        server_module="tianyi.platforms.MLU_590.ltx2_cakeify.server",
    )
