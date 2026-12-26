"""Generate a crash zoom from a reference image on MetaX C500."""

from pathlib import Path

from tianyi.models.remade_crash_zoom_in import infer as reference
from tianyi.models.remade_wan_i2v import run_adapter

if __name__ == "__main__":
    run_adapter(
        Path(reference.__file__).resolve().parent,
        __doc__,
        ffmpeg="/usr/bin/ffmpeg",
    )
