"""Generate video with LTX-2.3 Post-Apocalyptic on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_to_video

MODEL_DIR = Path(__file__).resolve().parents[3] / "models/ltx23_post_apocalyptic"

if __name__ == "__main__":
    run_text_to_video(
        MODEL_DIR,
        "5",
        __doc__,
        extra_server_args=(
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "LTXVideoDecode",
        ),
    )
