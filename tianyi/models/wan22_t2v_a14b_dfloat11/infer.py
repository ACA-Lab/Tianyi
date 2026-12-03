"""Generate Wan2.2 video with losslessly compressed BF16 denoisers."""

from pathlib import Path

from dfloat11 import DFloat11Model
from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import run_cli, write_rounded_video
from tianyi.models.wan_text_to_video import load_pipeline as load_wan


def load_pipeline(config):
    pipe = load_wan(config)
    for expert, weights in (
        (pipe.transformer, config["high_noise"]),
        (pipe.transformer_2, config["low_noise"]),
    ):
        checkpoint = snapshot_download(
            **weights, allow_patterns=["config.json", "*.safetensors"]
        )
        DFloat11Model.from_pretrained(
            checkpoint, bfloat16_model=expert, device="cpu", cpu_offload=True
        )
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        save_video=write_rounded_video,
    )
