"""Run Jasper's four-step FlashSDXL adapter on SDXL 1.0."""

from pathlib import Path

from huggingface_hub import hf_hub_download

from tianyi.models.stable_diffusion_xl import load_pipeline as load_xl_pipeline
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    pipe = load_xl_pipeline(config, device=device)
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(str(adapter.parent), weight_name=adapter.name)
    pipe.fuse_lora()
    return pipe


def main():
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
