"""Run the LingBot 30B-A3B Q3_K_M graph on a single MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.lingbot_30b_a3b_gguf.infer import format_caption
from tianyi.models.ltxv_webp import encode_webp_h264
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server

MODEL = Path(__file__).resolve().parents[3] / "models/lingbot_30b_a3b_gguf"


def prepare_server(work, config):
    prepare_native_server(work, config)
    for name in ("ComfyUI_Rebels_LingBot", "ComfyUI-GGUF"):
        source = Path("/opt/tianyi/lingbot-gguf") / name
        (work / "custom_nodes" / name).symlink_to(source, target_is_directory=True)


if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "2",
        __doc__,
        prepare_server,
        seed_nodes=("3",),
        seed_field="seed",
        save_node="4",
        prompt_key="prompt",
        format_prompt=format_caption,
        server_module="tianyi.platforms.MLU_590.lingbot_13b_comfy.server",
        encode=partial(
            encode_webp_h264,
            fps=24,
            preset="veryfast",
            crf=0,
            faststart=True,
            pixel_format="yuv444p",
            ffmpeg="/opt/tianyi/video-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2",
        ),
    )
