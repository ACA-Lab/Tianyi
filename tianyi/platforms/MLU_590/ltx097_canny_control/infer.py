"""Generate video with LTX 0.9.7 IC-LoRA and static Canny control on MLU590."""

import os
from pathlib import Path

from imageio_ffmpeg import get_ffmpeg_exe

from tianyi.models.ltx097_canny_control import infer
from tianyi.models.ltx_iclora_control import run_control_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server


def prepare_server(work, config):
    headless_server(work, config)
    os.environ["PATH"] = f"/opt/tianyi/ffmpeg42/bin:{os.environ['PATH']}"
    os.environ["VHS_FORCE_FFMPEG_PATH"] = get_ffmpeg_exe()
    os.environ["TIANYI_MLU_LTX_CNNL_TF32"] = "1"


if __name__ == "__main__":
    run_control_workflow(
        Path(infer.__file__).parent,
        __doc__,
        infer.prepare_canny_clips,
        prepare_server=prepare_server,
    )
