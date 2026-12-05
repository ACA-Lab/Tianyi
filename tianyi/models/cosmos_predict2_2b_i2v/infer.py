"""Generate a Cosmos Predict2 2B video from an image and prompt."""

from pathlib import Path

from diffusers import Cosmos2VideoToWorldPipeline

from tianyi.models.cosmos_predict2_video import run_cli

if __name__ == "__main__":
    run_cli(
        Cosmos2VideoToWorldPipeline,
        Cosmos2VideoToWorldPipeline.enable_model_cpu_offload,
        Path(__file__).with_name("config.json"),
        __doc__,
    )
