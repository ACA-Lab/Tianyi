"""Generate videos with HunyuanVideo 1.5 Rapid AIO through ComfyUI."""

from pathlib import Path

from PIL import Image

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.video_diffusion import write_video


def read_frames(files):
    for path in sorted(files):
        with Image.open(path) as frame:
            yield frame.convert("RGB")


def encode_video(files, output):
    write_video(read_frames(files), output, fps=16)


if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "3",
        __doc__,
        seed_nodes=("6",),
        seed_field="seed",
        save_node="8",
        encode=encode_video,
    )
