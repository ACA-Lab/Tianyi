"""Run Singularity LTX-2.3 OmniCine V1 on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

MODEL_DIR = Path(__file__).resolve().parents[3] / "models/singularity_ltx23_omnicine"

if __name__ == "__main__":
    run_image_workflow(
        MODEL_DIR,
        __doc__,
        image_node="24",
        prompt_node="5",
        copy_input=True,
        extra_server_args=(
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "tiled_decode",
        ),
    )
