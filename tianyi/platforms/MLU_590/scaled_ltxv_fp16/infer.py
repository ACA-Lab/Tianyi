"""Generate 97-frame videos with Scaled LTXV FP16 on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.ltxv_webp import encode_webp_h264
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server

MODEL = Path(__file__).resolve().parents[3] / "models/scaled_ltxv_fp16"


def prepare(work, config):
    config["server_args"].extend(
        ("--bf16-vae", "--bf16-unet", "--use-pytorch-cross-attention")
    )
    prepare_native_server(work, config)


if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "6",
        __doc__,
        prepare_adapter=prepare,
        seed_nodes=("72",),
        seed_field="noise_seed",
        save_node="41",
        server_module="tianyi.platforms.MLU_590.scaled_ltxv_fp16.server",
        encode=partial(
            encode_webp_h264,
            fps=24,
            preset="veryfast",
            faststart=True,
            ffmpeg="/opt/tianyi/ffmpeg44/bin/ffmpeg",
        ),
    )
