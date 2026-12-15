"""Generate 200-frame DAMO Text-to-Video clips on MetaX C500."""

from pathlib import Path

import numpy as np

from tianyi.models.damo_text_to_video import infer
from tianyi.models.video_diffusion import run_cli, write_video
from tianyi.platforms.MUXI_C500.modelscope_text_to_video_legacy.infer import (
    load_pipeline,
)


def save_video(frames, output, fps):
    pixels = (np.rint(frame * 255).astype(np.uint8) for frame in frames)
    write_video(pixels, output, fps)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        save_video=save_video,
    )
