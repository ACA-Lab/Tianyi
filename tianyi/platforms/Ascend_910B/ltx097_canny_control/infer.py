"""Generate a Canny-guided LTX-Video clip from a reference image."""

from pathlib import Path

import imageio_ffmpeg

from tianyi.models import ltx_iclora_control
from tianyi.models.ltx097_canny_control import infer
from tianyi.platforms.Ascend_910B.ltx_control import control_nodes


def main():
    root = Path("/opt/tianyi/ltx097-controls")
    plugins = [
        root / node
        for node in ("LTXVideo", "Essentials", "KJNodes", "VideoHelperSuite")
    ]
    with control_nodes(ltx_iclora_control, plugins):
        ltx_iclora_control.run_control_workflow(
            Path(infer.__file__).parent, __doc__, prepare_canny
        )


def prepare_canny(requests, folder, config):
    return infer.prepare_canny_clips(
        requests, folder, config, ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    )


if __name__ == "__main__":
    main()
