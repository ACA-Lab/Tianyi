"""Generate Sulphur 2 video and audio on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

MODELS = Path(__file__).resolve().parents[3] / "models"


def main(model="sulphur_2_q4_k_m"):
    run_text_workflow(
        MODELS / model,
        "30",
        __doc__,
        seed_nodes=("2",),
        save_node="45",
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-dynamic-vram",
            "--use-pytorch-cross-attention",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
        ),
    )


if __name__ == "__main__":
    main()
