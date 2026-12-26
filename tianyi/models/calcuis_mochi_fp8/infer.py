"""Generate a video with the calcuis FP8 Mochi workflow."""

from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageSequence

from tianyi.models.comfy_video import run_text_workflow


def encode_rgb(files, output):
    with (
        Image.open(files[0]) as source,
        imageio.get_writer(
            str(output),
            fps=24,
            codec="libx264rgb",
            pixelformat="rgb24",
            quality=None,
            macro_block_size=None,
            output_params=["-crf", "0", "-preset", "ultrafast"],
        ) as writer,
    ):
        for frame in ImageSequence.Iterator(source):
            writer.append_data(np.asarray(frame.convert("RGB")))


def main(*, extra_server_args=()):
    run_text_workflow(
        Path(__file__).resolve().parent,
        "6",
        __doc__,
        seed_nodes=("3",),
        seed_field="seed",
        save_node="28",
        encode=encode_rgb,
        extra_server_args=extra_server_args,
    )


if __name__ == "__main__":
    main()
