"""Generate video with LTX 0.9.7 IC-LoRA and static depth control on MLU590."""

import os
from functools import partial
from pathlib import Path

from imageio_ffmpeg import get_ffmpeg_exe

from tianyi.models.ltx097_depth_control.infer import prepare_depth_clips
from tianyi.models.ltx_iclora_control import run_control_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server


def prepare_server(work, config):
    headless_server(work, config)
    config["server_args"].extend(("--base-directory", "/opt/tianyi/ltx097-depth"))
    config.pop("custom_nodes")
    os.environ["VHS_FORCE_FFMPEG_PATH"] = get_ffmpeg_exe()


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_control_workflow(
        models / "ltx097_depth_control",
        __doc__,
        partial(prepare_depth_clips, ffmpeg="/opt/tianyi/ffmpeg44/bin/ffmpeg"),
        prepare_server=prepare_server,
    )
