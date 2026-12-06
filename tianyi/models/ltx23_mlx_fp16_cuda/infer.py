"""Generate videos on CUDA from the LTX-2.3 MLX FP16 checkpoint."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.ltx23_mlx_fp16_cuda.pack import resolve_component

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).parent,
        "4",
        __doc__,
        seed_nodes=("12", "35"),
        resolve=resolve_component,
    )
