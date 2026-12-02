"""Generate video with ModelScope Text-to-Video 1.7B Legacy."""

from pathlib import Path

import numpy as np

from tianyi.models.modelscope_t2v import load_pipeline
from tianyi.models.video_diffusion import run_cli, write_video


def encode_frames(frames, output, fps):
    pixels = ((np.clip(frame, 0, 1) * 255).astype(np.uint8) for frame in frames)
    write_video(pixels, output, fps)


if __name__ == "__main__":
    run_cli(
        load_pipeline, Path(__file__).with_name("config.json"), save_video=encode_frames
    )
