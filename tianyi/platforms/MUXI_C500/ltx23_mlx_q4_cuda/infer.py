"""Generate LTX-2.3 Distilled video and audio with INT4 weights on C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.ltx23_mlx_q4_cuda import infer

if __name__ == "__main__":
    run_text_workflow(
        Path(infer.__file__).parent,
        "4",
        __doc__,
        server_args=(
            "--disable-cuda-malloc",
            "--disable-smart-memory",
            "--async-offload",
            "1",
            "--reserve-vram",
            "8",
            "--disable-dynamic-vram",
            "--disable-all-custom-nodes",
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
        ),
    )
