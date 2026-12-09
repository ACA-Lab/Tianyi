"""Run the Wallace and Gromit LTXV adapter on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parents[3] / "models" / "ltxv_wallace_gromit",
        "4",
        __doc__,
        seed_nodes=("9",),
        extra_server_args=(
            "--disable-cuda-malloc",
            "--disable-smart-memory",
            "--disable-all-custom-nodes",
            "--async-offload",
            "1",
            "--reserve-vram",
            "12",
        ),
    )
