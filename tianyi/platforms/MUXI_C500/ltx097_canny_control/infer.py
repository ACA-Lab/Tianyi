"""Generate Canny-conditioned clips with LTX-Video 0.9.7 on MetaX C500."""

import os
from functools import partial
from pathlib import Path

from tianyi.models.ltx097_canny_control import infer

if __name__ == "__main__":
    maca_ffmpeg = Path("/opt/maca/ffmpeg")
    os.environ["VHS_FORCE_FFMPEG_PATH"] = str(maca_ffmpeg / "bin/ffmpeg")
    os.environ["LD_LIBRARY_PATH"] += f":{maca_ffmpeg}/lib:{maca_ffmpeg}/thirdparty/lib"
    infer.run_control_workflow(
        Path(infer.__file__).resolve().parent,
        __doc__,
        partial(infer.prepare_canny_clips, ffmpeg="/opt/tianyi/ffmpeg42/bin/ffmpeg"),
        custom_nodes="/opt/tianyi/ltx097-canny-nodes",
    )
