"""Generate a Cosmos Predict2 14B video from an image and prompt."""

from pathlib import Path

import torch
from accelerate import cpu_offload
from diffusers import Cosmos2VideoToWorldPipeline
from diffusers.hooks import apply_group_offloading

from tianyi.models.cosmos_predict2_video import run_cli

DEVICE = torch.device("cuda:0")


class Cosmos14BPipeline(Cosmos2VideoToWorldPipeline):
    @property
    def _execution_device(self):
        return DEVICE


def place_pipeline(pipe):
    pipe._exclude_from_cpu_offload = ["safety_checker"]
    apply_group_offloading(
        pipe.transformer,
        onload_device=DEVICE,
        offload_device=torch.device("cpu"),
        offload_type="block_level",
        num_blocks_per_group=1,
        use_stream=True,
        record_stream=True,
    )
    cpu_offload(pipe.text_encoder, execution_device=DEVICE)
    cpu_offload(pipe.vae, execution_device=DEVICE)
    pipe.vae.enable_tiling()


if __name__ == "__main__":
    run_cli(
        Cosmos14BPipeline,
        place_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
    )
