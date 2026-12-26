"""Generate illustrations with RouWei 0.8 on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parents[3] / "models/rouwei_08",
        "2",
        __doc__,
        seed_nodes=("5",),
        seed_field="seed",
        save_node="7",
        output_prefix="image",
        server_module=f"{__package__}.server",
    )
