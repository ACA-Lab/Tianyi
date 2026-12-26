"""Generate synchronized video and audio with Sulphur 2 Distilled FP8 on MLU590."""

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
        models / "sulphur_2_distilled_fp8",
        "4",
        __doc__,
        prepare_server,
        server_module=f"{__package__}.server",
    )
