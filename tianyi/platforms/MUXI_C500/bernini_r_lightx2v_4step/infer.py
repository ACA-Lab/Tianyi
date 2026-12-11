"""Generate video with Bernini-R LightX2V on MetaX C500."""

from pathlib import Path

from tianyi.models.bernini_r_lightx2v_4step import infer
from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(infer.__file__).parent,
        "9",
        __doc__,
        seed_nodes=("15",),
        save_node="19",
        server_args=(
            "--disable-all-custom-nodes",
            "--disable-cuda-malloc",
            "--disable-smart-memory",
            "--async-offload",
            "1",
            "--reserve-vram",
            "8",
            "--disable-dynamic-vram",
        ),
    )
