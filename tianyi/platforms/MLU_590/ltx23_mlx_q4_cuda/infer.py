"""Generate video and audio with the distilled LTX-2.3 INT4 checkpoint on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server


def prepare_server(work, config):
    prepare_native_server(work, config)
    config["server_args"].extend(
        ("--disable-dynamic-vram", "--use-pytorch-cross-attention")
    )


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_text_workflow(
        models / "ltx23_mlx_q4_cuda",
        "4",
        __doc__,
        prepare_server,
        server_module=f"{__package__}.server",
    )
