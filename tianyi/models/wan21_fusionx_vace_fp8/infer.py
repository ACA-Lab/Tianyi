"""Generate a video with Wan2.1 FusionX VACE FP8."""

from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageSequence

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.png_video import encode_frames


def encode_webp(files, output):
    with Image.open(files[0]) as animation, TemporaryDirectory() as directory:
        frames = []
        for index, frame in enumerate(ImageSequence.Iterator(animation)):
            path = Path(directory) / f"{index:04d}.png"
            frame.convert("RGB").save(path)
            frames.append(path)
        encode_frames(frames, output, fps=16, crf=23)


def main(server_args=None):
    run_image_to_video(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="6",
        prompt_node="4",
        seed_nodes=("9",),
        seed_field="seed",
        save_node="11",
        encode=encode_webp,
        server_args=server_args,
    )


if __name__ == "__main__":
    main()
