"""Generate a video with the Calcuis LTXV 0.9.6 Dev F16 workflow."""

from pathlib import Path

from PIL import Image

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.video_diffusion import write_video


def encode_pngs(files, output):
    def frames():
        for path in files:
            with Image.open(path) as image:
                yield image.convert("RGB")

    write_video(frames(), output, fps=24)


if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "4",
        __doc__,
        seed_nodes=("7",),
        seed_field="noise_seed",
        save_node="9",
        encode=encode_pngs,
    )
