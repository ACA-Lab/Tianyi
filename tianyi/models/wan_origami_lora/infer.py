"""Generate origami-style videos with the Wan2.1 14B adapter."""

from pathlib import Path

from diffusers import UniPCMultistepScheduler
from diffusers.utils import export_to_video
from huggingface_hub import hf_hub_download

from tianyi.models.video_diffusion import run_cli
from tianyi.models.wan_text_to_video import load_pipeline


def load_origami(config):
    pipe = load_pipeline(config)
    pipe.scheduler = UniPCMultistepScheduler.from_config(
        pipe.scheduler.config, flow_shift=config["flow_shift"]
    )
    pipe.to("cuda")
    pipe.load_lora_weights(hf_hub_download(**config["adapter"]))
    return pipe


if __name__ == "__main__":
    run_cli(
        load_origami,
        Path(__file__).with_name("config.json"),
        save_video=export_to_video,
    )
