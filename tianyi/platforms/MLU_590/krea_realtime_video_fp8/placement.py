"""Place the author sampler and its per-block cache on two MLU590 cards."""

from functools import partial

from tianyi.models.krea_realtime_video_fp8.placement import (
    DeviceMasks,
    RoutedVAE,
    allocate_cache,
    move,
)


def route_block(module, args, kwargs):
    target = next(module.parameters()).device
    # RoPE is evaluated in complex128 on the host.
    return move(args, target), {
        key: value if key in ("freqs", "grid_sizes") else move(value, target)
        for key, value in kwargs.items()
    }


def shard(models):
    primary, secondary = "mlu:0", "mlu:1"
    models.transformer.to(primary)
    models.text_encoder.to(secondary)
    models.vae_encoder = RoutedVAE(models.vae_encoder, primary)
    models.vae_decoder = RoutedVAE(models.vae_decoder, secondary)
    model = models.transformer.model
    for index, block in enumerate(model.blocks):
        block.to(primary if index < 20 else secondary)
        block.register_forward_pre_hook(route_block, with_kwargs=True)
    model.head.to(primary)
    model.head.register_forward_pre_hook(route_block, with_kwargs=True)
    build_mask = model._prepare_blockwise_causal_attn_mask

    def masks(_device, *args, **kwargs):
        return DeviceMasks(
            {
                device: build_mask(device, *args, **kwargs)
                for device in (primary, secondary)
            }
        )

    model._prepare_blockwise_causal_attn_mask = masks
    pipeline = models.pipeline
    pipeline.vae = models.vae_decoder
    pipeline.kv_cache1 = None
    pipeline.crossattn_cache = None
    pipeline._initialize_kv_cache = partial(allocate_cache, pipeline, False)
    pipeline._initialize_crossattn_cache = partial(allocate_cache, pipeline, True)
