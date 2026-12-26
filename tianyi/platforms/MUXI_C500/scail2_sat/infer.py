"""Generate pose-driven video with SCAIL-2 SAT on MetaX C500."""

import os

from tianyi.models.scail2_sat.infer import main

if __name__ == "__main__":
    os.environ.update(
        IMAGEIO_FFMPEG_EXE="/opt/tianyi/ltx23/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2",
        SCAIL2_COMPONENT_OFFLOAD="1",
        SCAIL2_INFERENCE_NO_TRAINING_IMPORT="1",
        SCAIL2_SLICE_FULL_CHECKPOINT="1",
        TMPDIR="/outputs",
    )
    main()
