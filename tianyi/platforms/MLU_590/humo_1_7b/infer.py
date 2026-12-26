"""Run HuMo's text, image and audio sampler on one MLU590."""

import torch
import torch.distributed as dist
import torch_mlu  # noqa: F401
from common.config import create_object
from humo.models.wan_modules.model_humo import WanAttentionBlock
from humo.models.wan_modules.vae import WanVAE
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
)
from torch.distributed.fsdp import (
    MixedPrecision,
    ShardingStrategy,
)

from tianyi.models.humo_1_7b.infer import main


def wrap_block(module, recurse, nonwrapped_numel):
    return recurse or isinstance(module, WanAttentionBlock)


def load_pipeline(config):
    pipeline = create_object(config)
    pipeline.sp_size = 1
    pipeline.vae_stride = config.vae.vae_stride
    model = create_object(config.dit.model).eval().requires_grad_(False)
    state = torch.load(
        config.dit.checkpoint_dir, map_location="cpu", mmap=True, weights_only=True
    )
    model.load_state_dict(state)
    del state

    # Single-rank FSDP keeps FP32 parameters and casts each block to BF16.
    pipeline.dit = FSDP(
        model.to(device="mlu:0", dtype=torch.float32),
        auto_wrap_policy=wrap_block,
        sharding_strategy=ShardingStrategy._HYBRID_SHARD_ZERO2,
        device_id=torch.mlu.current_device(),
        sync_module_states=True,
        forward_prefetch=True,
        limit_all_gathers=False,
        mixed_precision=MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.float32,
        ),
    )
    pipeline.vae = WanVAE(
        vae_pth=config.vae.checkpoint, device=torch.device("mlu:0"), dtype=torch.float32
    )
    pipeline.configure_text_model(device="cpu")
    pipeline.text_encoder.model.to(dtype=torch.bfloat16)
    pipeline.configure_wav2vec(device="cpu")
    return pipeline


if __name__ == "__main__":
    try:
        main(load=load_pipeline, device="mlu:0")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
