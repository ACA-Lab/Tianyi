"""Generate images with the two-stage FLUX Krea BLAZE workflow on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "6",
        __doc__,
        seed_nodes=("81",),
        seed_field="value",
        save_node="56",
        output_prefix="image",
        extra_server_args=(
            "--disable-dynamic-vram",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "essentials",
        ),
    )
