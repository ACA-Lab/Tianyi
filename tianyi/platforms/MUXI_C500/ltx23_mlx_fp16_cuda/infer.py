"""Generate video and audio from the LTX-2.3 MLX FP16 checkpoint on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.ltx23_mlx_fp16_cuda.pack import resolve_component

MODEL_DIR = Path(__file__).resolve().parents[3] / "models/ltx23_mlx_fp16_cuda"

if __name__ == "__main__":
    run_text_workflow(
        MODEL_DIR,
        "4",
        __doc__,
        seed_nodes=("12", "35"),
        resolve=resolve_component,
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-all-custom-nodes",
        ),
    )
