"""Animate a reference portrait with LTX Best Face ID on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

MODEL_DIR = Path(__file__).resolve().parents[3] / "models/ltx_best_face_id"

if __name__ == "__main__":
    run_image_workflow(
        MODEL_DIR,
        __doc__,
        image_node="12",
        prompt_node="5",
        seed_nodes=("14",),
        save_node="23",
        copy_input=True,
        extra_server_args=(
            "--disable-dynamic-vram",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "BFSIdentityOverlap",
        ),
    )
