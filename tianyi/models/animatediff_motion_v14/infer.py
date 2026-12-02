"""Generate video with AnimateDiff Motion Adapter v1.4."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio.v2 as imageio
import numpy as np
from diffusers import DDIMScheduler
from diffusers.utils import export_to_gif
from PIL import Image, ImageSequence

from tianyi.models.animatediff_motion import load_pipeline
from tianyi.models.video_diffusion import run_cli


def write_gif_timeline(frames, output, fps):
    """Preserve the palette and frame durations of the original GIF in an RGB MP4."""
    with TemporaryDirectory() as directory:
        gif = Path(directory) / "clip.gif"
        export_to_gif(frames, str(gif), fps=fps)
        with (
            Image.open(gif) as source,
            imageio.get_writer(
                output,
                fps=fps,
                codec="libx264rgb",
                pixelformat="rgb24",
                quality=None,
                macro_block_size=1,
                ffmpeg_params=["-crf", "0"],
            ) as writer,
        ):
            for frame in ImageSequence.Iterator(source):
                rgb = np.asarray(frame.convert("RGB"))
                for _ in range(round(frame.info["duration"] * fps / 1000)):
                    writer.append_data(rgb)


if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, scheduler_class=DDIMScheduler),
        Path(__file__).with_name("config.json"),
        write_gif_timeline,
    )
