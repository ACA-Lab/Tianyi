"""Generate audio-reactive LTX 2.3 videos on MetaX C500."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.ltx_audio_reactive.infer import audio_prompt

MODEL = Path(__file__).resolve().parents[3] / "models/ltx_audio_reactive"


def main():
    config = json.loads((MODEL / "config.json").read_text())
    run_image_to_video(
        MODEL,
        __doc__,
        image_node="30",
        prompt_node="5",
        format_prompt=audio_prompt,
        server_args=[
            *config["server_args"],
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "LTXVideoDecode",
        ],
    )


if __name__ == "__main__":
    main()
