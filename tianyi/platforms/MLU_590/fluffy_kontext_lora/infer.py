"""Apply Fluffy Kontext LoRA to a reference image on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parents[3] / "models/fluffy_kontext_lora",
        __doc__,
        image_node="133",
        prompt_node="181",
        seed_nodes=("178",),
        seed_field="seed",
        save_node="180",
        server_module=f"{__package__}.server",
    )
