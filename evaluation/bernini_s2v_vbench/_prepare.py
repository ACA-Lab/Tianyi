"""Prepare the portrait, speaker mask and audio used in the Bernini-R-S2V demo."""

import subprocess
from pathlib import Path
from shutil import copyfile

from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw

REPO = "rzgar/Bernini-R-S2V"
REVISION = "94a67b44b54ed512a8b0eb44ac8ec1f088ea2336"
DEMO = "ComfyUI-WanBerniniS2V_v2/demo_assets"


def prepare(output):
    portrait = hf_hub_download(REPO, f"{DEMO}/dude.jpg", revision=REVISION)
    speech = hf_hub_download(REPO, f"{DEMO}/Im the Dude.wav", revision=REVISION)
    copyfile(portrait, output / "source.jpg")
    with Image.open(portrait) as image:
        rgba = image.convert("RGBA")
    alpha = Image.new("L", rgba.size, 255)
    ImageDraw.Draw(alpha).ellipse((300, 90, 565, 315), fill=0)
    rgba.putalpha(alpha)
    rgba.save(output / "speaker_mask.png")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            speech,
            "-t",
            "3.5",
            "-ar",
            "16000",
            "-ac",
            "1",
            output / "speech.wav",
        ],
        check=True,
    )


if __name__ == "__main__":
    prepare(Path("/outputs"))
