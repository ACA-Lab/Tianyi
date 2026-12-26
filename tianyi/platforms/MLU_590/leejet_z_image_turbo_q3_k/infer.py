"""Generate images with Leejet Z-Image-Turbo Q3_K on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parents[3] / "models/leejet_z_image_turbo_q3_k",
        "4",
        __doc__,
        seed_nodes=("7",),
        seed_field="seed",
        save_node="9",
        output_prefix="image",
        server_module=f"{__package__}.server",
    )
