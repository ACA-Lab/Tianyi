"""Shard the native 40-block model and its attention caches across two A100s."""

from functools import partial

import torch


class DeviceMasks:
    """A native block mask built on each participating GPU."""

    def __init__(self, masks):
        self.masks = masks


def move(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, DeviceMasks):
        return value.masks[str(device)]
    if isinstance(value, dict):
        return {k: move(v, device) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(move(v, device) for v in value)
    return value


class RoutedVAE(torch.nn.Module):
    def __init__(self, module, device):
        super().__init__()
        self.inner = module.to(device)
        self.route_device = device

    def forward(self, *args, **kwargs):
        return self.inner(
            *move(args, self.route_device), **move(kwargs, self.route_device)
        )

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("inner"), name)


def route_inputs(module, args, kwargs):
    device = next(module.parameters()).device
    return move(args, device), move(kwargs, device)


def allocate_cache(pipeline, cross, batch_size, dtype, device):
    config = pipeline.generator.model.config
    heads = config.num_heads
    if cross:
        count = getattr(config, "text_len", 512)
        attr = "crossattn_cache"
        state = {"is_init": False}
    else:
        count = (
            32760
            if pipeline.local_attn_size == -1
            else pipeline.local_attn_size * pipeline.frame_seq_length
        )
        attr = "kv_cache1"
        state = {"global_end_index": 0, "local_end_index": 0}
    shape = [batch_size, count, heads, config.dim // heads]
    blocks = pipeline.generator.model.blocks
    old = getattr(pipeline, attr, None)
    usable = (
        old is not None
        and len(old) == len(blocks)
        and all(
            all(
                list(item[key].shape) == shape
                and item[key].device == next(block.parameters()).device
                for key in ("k", "v")
            )
            for item, block in zip(old, blocks)
        )
    )
    if usable:
        for item in old:
            item["k"].zero_()
            item["v"].zero_()
            item.update(state)
    else:
        cache = []
        for block in blocks:
            target = next(block.parameters()).device
            cache.append(
                {
                    **{
                        key: torch.zeros(shape, dtype=dtype, device=target)
                        for key in ("k", "v")
                    },
                    **state,
                }
            )
        setattr(pipeline, attr, cache)
    if not cross:
        pipeline.k_shape = shape
        pipeline.v_shape = shape


def shard(models):
    models.transformer.to("cuda:0")
    models.text_encoder.to("cuda:1")
    models.vae_encoder = RoutedVAE(models.vae_encoder, "cuda:0")
    models.vae_decoder = RoutedVAE(models.vae_decoder, "cuda:1")
    pipeline = models.pipeline
    pipeline.vae = models.vae_decoder
    model = models.transformer.model
    for index, block in enumerate(model.blocks):
        block.to("cuda:0" if index < 20 else "cuda:1")
        block.register_forward_pre_hook(route_inputs, with_kwargs=True)
    model.head.to("cuda:0")
    model.head.register_forward_pre_hook(route_inputs, with_kwargs=True)
    build_mask = model._prepare_blockwise_causal_attn_mask

    def masks(device, *args, **kwargs):
        return DeviceMasks(
            {d: build_mask(d, *args, **kwargs) for d in ("cuda:0", "cuda:1")}
        )

    model._prepare_blockwise_causal_attn_mask = masks
    pipeline.kv_cache1 = None
    pipeline.crossattn_cache = None
    pipeline._initialize_kv_cache = partial(allocate_cache, pipeline, False)
    pipeline._initialize_crossattn_cache = partial(allocate_cache, pipeline, True)
