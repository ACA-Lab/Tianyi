"""Generate images with the SD 1.5 hypernetwork 1l52ve on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parents[3]
        / "models"
        / "hypernetwork_collection_1l52ve",
        "3",
        __doc__,
        seed_nodes=("6",),
        seed_field="seed",
        save_node="8",
        output_prefix="hypernetwork",
        extra_server_args=("--disable-dynamic-vram",),
    )
