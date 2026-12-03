"""Generate images with the Qwen Image Realism adapter on one A100."""

from pathlib import Path

from diffusers import QwenImagePipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.qwen_quanto import load_pipeline as load_quanto_pipeline
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    base = snapshot_download(**config["base"])
    pipe = load_quanto_pipeline(base, QwenImagePipeline)
    adapter = Path(hf_hub_download(**config["lora"]))
    pipe.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name="lora"
    )
    return pipe.to("cuda")


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
