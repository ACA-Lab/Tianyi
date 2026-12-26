"""Generate a video with Arcane Jinx LTX 2.3 on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

MODEL_DIR = Path(__file__).resolve().parents[3] / "models/arcane_jinx_ltx"

if __name__ == "__main__":
    run_text_workflow(
        MODEL_DIR,
        "5",
        __doc__,
        extra_server_args=(
            "--use-pytorch-cross-attention",
            "--disable-dynamic-vram",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "LTXVideoDecode",
        ),
    )
