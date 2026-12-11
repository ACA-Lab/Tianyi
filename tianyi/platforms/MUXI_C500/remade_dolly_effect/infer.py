"""Animate a reference image with Remade Dolly Effect on MetaX C500."""

from pathlib import Path

from tianyi.models.remade_dolly_effect import infer
from tianyi.models.remade_wan_i2v import run_adapter

if __name__ == "__main__":
    run_adapter(
        Path(infer.__file__).parent,
        __doc__,
        ffmpeg="/opt/tianyi/vace-preview/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2",
    )
