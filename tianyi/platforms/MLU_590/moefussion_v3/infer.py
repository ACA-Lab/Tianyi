"""Generate images with moeFussion v3.0.0 on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server


def prepare_server(work, config):
    (work / "custom_nodes").mkdir()
    config["server_args"] = [
        "--base-directory",
        work,
        "--gpu-only",
        "--use-pytorch-cross-attention",
        "--disable-xformers",
        "--bf16-unet",
        "--bf16-vae",
        "--fp16-text-enc",
        "--preview-method",
        "none",
    ]
    headless_server(work, config)


if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models/moefussion_v3"
    run_text_workflow(
        model,
        "3",
        __doc__,
        prepare_adapter=prepare_server,
        seed_nodes=("6",),
        seed_field="seed",
        save_node="8",
        output_prefix="image",
    )
