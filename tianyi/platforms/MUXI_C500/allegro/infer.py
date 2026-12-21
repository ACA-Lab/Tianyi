"""Generate 88-frame Allegro clips on MetaX C500."""

from pathlib import Path

from tianyi.models.allegro import infer
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MUXI_C500.allegro_t2v_40x720p.infer import load_pipeline

if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"))
