"""Generate an image with the 1l52ve hypernetwork on Stable Diffusion 1.5."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).parent,
        "3",
        __doc__,
        seed_nodes=("6",),
        seed_field="seed",
        save_node="8",
        output_prefix="hypernetwork",
    )
