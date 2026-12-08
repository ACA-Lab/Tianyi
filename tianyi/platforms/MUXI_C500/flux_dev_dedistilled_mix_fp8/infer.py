"""Generate images with the Dedistilled Mix Tuned FLUX Dev FP8 checkpoint on C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

MODEL_DIR = Path(__file__).resolve().parents[3] / "models/flux_dev_dedistilled_mix_fp8"

if __name__ == "__main__":
    run_text_workflow(
        MODEL_DIR,
        "4",
        __doc__,
        seed_nodes=("7",),
        save_node="13",
        output_prefix="image",
        extra_server_args=(
            "--bf16-vae",
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-all-custom-nodes",
        ),
    )
