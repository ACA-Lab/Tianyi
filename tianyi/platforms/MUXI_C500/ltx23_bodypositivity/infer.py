"""Run the Bodypositivity zoom-guide workflow on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.ltx_zoom_control import write_zoom_control

MODEL_DIR = Path(__file__).resolve().parents[3] / "models/ltx23_bodypositivity"

if __name__ == "__main__":
    run_image_workflow(
        MODEL_DIR,
        __doc__,
        image_node="8",
        prompt_node="5",
        seed_nodes=("16",),
        save_node="26",
        prepare_video=partial(
            write_zoom_control,
            ffmpeg=("/opt/tianyi/ffmpeg44/bin/ffmpeg", "-cpuflags", "-avx512"),
            encoder_options=("-x264-params", "asm=avx2"),
        ),
        extra_server_args=(
            "--disable-dynamic-vram",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "LTXVideoDecode",
        ),
    )
