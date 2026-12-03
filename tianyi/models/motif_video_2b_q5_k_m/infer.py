"""Generate clips with Motif-Video 2B Q5_K_M and the native FlowMatchEuler scheduler."""

from pathlib import Path

from tianyi.models.motif_video import load_pipeline
from tianyi.models.video_diffusion import run_cli

if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"))
