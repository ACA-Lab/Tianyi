"""Run SDXL with the original Perturbed Attention Guidance pipeline."""

from pathlib import Path

import torch
from diffusers.utils.dynamic_modules_utils import get_class_from_dynamic_module
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0"):
    source = Path(hf_hub_download(**config["pipeline"]))
    author_pipeline = get_class_from_dynamic_module(
        str(source.parent),
        source.name,
        class_name="StableDiffusionXLPipeline",
        local_files_only=True,
    )

    class PAGPipeline(author_pipeline):
        def upcast_vae(self):
            self.vae.float()

    base = snapshot_download(**config["base"], allow_patterns=config["base_files"])
    return PAGPipeline.from_pretrained(
        base, torch_dtype=torch.float16, local_files_only=True
    ).to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
