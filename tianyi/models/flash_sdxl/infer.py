"""Run the FlashSDXL LoRA on Stable Diffusion XL 1.0."""

from pathlib import Path

from diffusers import LCMScheduler
from huggingface_hub import hf_hub_download

from tianyi.models.stable_diffusion_xl import load_pipeline as load_xl_pipeline
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0", *, fuse=False, upcast_vae=True):
    pipe = load_xl_pipeline(config, device="cpu", upcast_vae=upcast_vae)
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name="flash"
    )
    pipe.set_adapters(["flash"], adapter_weights=[config["adapter_scale"]])
    if fuse:
        pipe.fuse_lora()
    pipe.scheduler = LCMScheduler.from_config(config["lcm_config"])
    return pipe.to(device)


def main():
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
