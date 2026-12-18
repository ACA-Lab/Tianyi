"""Generate videos with Mochi 1 Transformer 42 on MetaX C500."""

from pathlib import Path

from diffusers.utils import export_to_video

from tianyi.models.mochi_1_transformer_42 import infer
from tianyi.models.video_diffusion import run_cli

if __name__ == "__main__":
    run_cli(
        infer.load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        save_video=export_to_video,
    )
