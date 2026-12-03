"""Generate a Sulphur 2 clip with the MLX Q4 weights on CUDA."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

from .convert import prepare_checkpoint

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "4",
        __doc__,
        prepare_adapter=prepare_checkpoint,
        seed_nodes=("12", "35"),
    )
