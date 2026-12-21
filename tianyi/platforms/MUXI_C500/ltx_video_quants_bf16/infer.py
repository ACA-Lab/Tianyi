"""Animate a reference image with LTX-Video 0.9 2B BF16 on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.ltx_video_quants_bf16 import infer

if __name__ == "__main__":
    infer.run_image_workflow(
        Path(infer.__file__).parent,
        __doc__,
        image_node="15",
        prompt_node="4",
        seed_nodes=("7",),
        save_node="9",
        copy_input=True,
        encode=partial(infer.encode_frames, fps=25),
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ltx09",
        ),
    )
