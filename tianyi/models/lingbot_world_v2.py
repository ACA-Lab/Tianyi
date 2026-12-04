"""Shared causal-fast inference for LingBot World V2 checkpoints."""

import gc

from tianyi.models.lingbot_world import save_clip

ACTION_PATH = "/opt/tianyi/lingbot-world-v2/examples/03"


def generate_batch(
    requests,
    checkpoint,
    recipe,
    rank,
    local_rank,
    offload_model,
    *,
    assets_dir=None,
    t5_fsdp=True,
):
    import torch
    import torch.distributed as dist
    from PIL import Image
    from wan.configs import MAX_AREA_CONFIGS, WAN_CONFIGS
    from wan.image2video import WanI2VCausal

    config = WAN_CONFIGS["i2v-A14B"]
    pipeline = WanI2VCausal(
        config=config,
        checkpoint_dir=checkpoint,
        device_id=local_rank,
        rank=rank,
        dit_fsdp=True,
        t5_fsdp=t5_fsdp,
        use_sp=True,
        local_attn_size=recipe["local_attn_size"],
        sink_size=recipe["sink_size"],
        infer_mode="causal_fast",
        assets_dir=assets_dir,
    )
    for request in requests:
        with Image.open(request["image"]) as source:
            image = source.convert("RGB")
        video = pipeline.generate(
            request["prompt"],
            image,
            action_path=ACTION_PATH,
            max_area=MAX_AREA_CONFIGS[recipe["size"]],
            frame_num=recipe["frames"],
            chunk_size=recipe["chunk_size"],
            shift=config.sample_shift,
            seed=request["seed"],
            offload_model=offload_model,
        )
        if rank == 0:
            save_clip(video, request["output"], config.sample_fps)
        del video
        dist.barrier()
    del pipeline
    gc.collect()
    torch.cuda.empty_cache()
