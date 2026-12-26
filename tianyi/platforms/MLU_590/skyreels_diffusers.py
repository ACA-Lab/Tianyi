"""Load SkyReels V2 14B with group offload on one MLU590."""

import torch
from diffusers import AutoModel, UniPCMultistepScheduler
from huggingface_hub import snapshot_download

from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config, *, pipeline, blocks, stream=False):
    set_precision()
    root = snapshot_download(**config["checkpoint"])
    vae = AutoModel.from_pretrained(root, subfolder="vae", torch_dtype=torch.float32)
    pipe = pipeline.from_pretrained(root, vae=vae, torch_dtype=torch.bfloat16)
    pipe.scheduler = UniPCMultistepScheduler.from_config(
        pipe.scheduler.config, flow_shift=8.0
    )
    pipe.enable_group_offload(
        onload_device=torch.device("mlu"),
        offload_device=torch.device("cpu"),
        offload_type="block_level",
        num_blocks_per_group=blocks,
        non_blocking=stream,
        use_stream=stream,
        record_stream=stream,
    )
    pipe.vae.enable_tiling()
    return pipe
