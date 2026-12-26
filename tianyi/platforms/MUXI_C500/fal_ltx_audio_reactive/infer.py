"""Animate a still image to a reference beat with fal LTX 2.3 on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.fal_ltx_audio_reactive.infer import audio_prompt

MODEL = Path(__file__).resolve().parents[3] / "models/fal_ltx_audio_reactive"

if __name__ == "__main__":
    run_image_to_video(
        MODEL,
        __doc__,
        image_node="30",
        prompt_node="5",
        format_prompt=audio_prompt,
        extra_server_args=[
            "--disable-dynamic-vram",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "LTXVideoDecode",
        ],
    )
