"""Run the Diffusers release of LingBot World V2 on four MLU590 cards."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch_mlu  # noqa: F401
from huggingface_hub import snapshot_download
from wan.distributed.util import init_distributed_group

from tianyi.models.lingbot_world_v2 import generate_batch
from tianyi.models.lingbot_world_v2_causal_fast_diffusers import infer
from tianyi.models.video_diffusion import read_requests


def main():
    requests = read_requests(__doc__, image_conditioned=True)
    recipe = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    snapshot = snapshot_download(**recipe["checkpoint"])
    assets = snapshot_download(**recipe["native_assets"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.mlu.set_device(local_rank)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    dist.init_process_group("cncl")
    try:
        init_distributed_group()
        with TemporaryDirectory() as folder:
            infer.transformer_layout(snapshot, Path(folder))
            generate_batch(
                requests,
                folder,
                recipe,
                dist.get_rank(),
                local_rank,
                offload_model=False,
                assets_dir=assets,
                t5_fsdp=False,
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
