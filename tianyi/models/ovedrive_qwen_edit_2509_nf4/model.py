"""Load Ovedrive’s packed NF4 transformer and vision-language encoder."""

import torch
from diffusers import DiffusionPipeline


def load_pipeline(config):
    torch.set_num_threads(8)
    pipe = DiffusionPipeline.from_pretrained(
        config["repo_id"], revision=config["revision"], torch_dtype=torch.bfloat16
    )
    pipe.enable_model_cpu_offload()
    return pipe
