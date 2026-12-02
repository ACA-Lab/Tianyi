"""Edit a source image with the resident two-A100 Klein KV pipeline."""

from functools import partial
from pathlib import Path

import torch
from accelerate.hooks import AlignDevicesHook, add_hook_to_module
from diffusers import Flux2KleinKVPipeline

from tianyi.models.flux2_klein.model import edit
from tianyi.models.image_to_image import run_cli


class TwoGPUKleinKVPipeline(Flux2KleinKVPipeline):
    @property
    def _execution_device(self):
        return self.transformer.device


def load_pipeline(config):
    pipe = TwoGPUKleinKVPipeline.from_pretrained(
        config["repo_id"], revision=config["revision"], torch_dtype=torch.bfloat16
    )
    pipe.vae.to("cuda:0")
    pipe.transformer.to("cuda:0")
    pipe.text_encoder.to("cuda:1")
    add_hook_to_module(
        pipe.text_encoder,
        AlignDevicesHook(execution_device="cuda:1", io_same_device=True),
    )
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        partial(edit, image_list=False),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
