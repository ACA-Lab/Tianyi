"""Generate video and audio with LTX-2.3 Bodypositivity."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.ltx_zoom_control import write_zoom_control

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="8",
        prompt_node="5",
        seed_nodes=("16",),
        save_node="26",
        prepare_video=write_zoom_control,
    )
