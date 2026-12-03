"""Generate a video with Bernini-R's high- and low-noise Q4_K_M experts."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "5",
        __doc__,
        seed_nodes=("11",),
        save_node="16",
        output_key="berninir_video",
    )
