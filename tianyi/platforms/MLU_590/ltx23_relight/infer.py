"""Change the direction of sunlight in a video with LTX-2.3 Relight on MLU590."""

from pathlib import Path

from tianyi.models.ltx_video_edit import run_cli
from tianyi.platforms.MLU_590.ltx_video_edit import edit_server


def relight_server(work, args):
    return edit_server(
        work,
        [
            *args,
            "--fp32-vae",
            "--bf16-unet",
            "--fp16-text-enc",
            "--disable-dynamic-vram",
            "--use-pytorch-cross-attention",
            "--disable-xformers",
        ],
    )


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(models / "ltx23_relight", __doc__, server=relight_server)
