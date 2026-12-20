"""Generate video and audio with Drbaph LTX-2.3 FP8 on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

MODEL_DIR = Path(__file__).resolve().parents[3] / "models/drbaph_ltx23_fp8"

if __name__ == "__main__":
    run_image_workflow(
        MODEL_DIR,
        __doc__,
        image_node="269",
        prompt_node="319",
        prompt_key="value",
        seed_nodes=("277",),
        save_node="75",
        extra_server_args=("--disable-all-custom-nodes",),
    )
