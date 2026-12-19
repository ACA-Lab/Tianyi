"""Edit an RGB image with Qwen Edit 2509 Upscale2K on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.qwen_edit_upscale import run

if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3]
        / "models/qwen_edit_2509_upscale_2k/config.json"
    )
    run(config, __doc__)
