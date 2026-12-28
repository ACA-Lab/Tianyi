"""SpatialGen multi-view attention and SDE noise on Ascend."""

import torch

from tianyi.platforms.Ascend_910B.noise import PhiloxNoise


def attention(query, key, value, attn_bias=None, op=None, scale=None):
    import torch_npu

    if attn_bias is not None or op is not None or query.ndim != 3:
        raise ValueError("SpatialGen expects unmasked attention with packed heads")
    # Only split independent heads. Each head attends across all grouped views.
    block = min(128, max(1, 524288 // max(query.size(1), key.size(1))))
    output = torch.empty_like(query)
    for start in range(0, len(query), block):
        batch = slice(start, start + block)
        q, k, v = (tensor[batch].unsqueeze(1) for tensor in (query, key, value))
        result = torch_npu.npu_fusion_attention(
            q, k, v, 1, "BNSD", scale=scale, keep_prob=1.0, sparse_mode=0
        )[0]
        output[batch].copy_(result.squeeze(1))
    return output


def configure(pipeline, seed):
    from diffusers.schedulers import scheduling_dpmsolver_multistep
    from diffusers_spatialgen.models.mvmm_attention import (
        CustomAttention,
        CustomJointAttention,
    )
    from diffusers_spatialgen.pipelines import pipeline_sd

    # Both passes and all scheduler steps share one stream in the inference process.
    stream = PhiloxNoise(seed, fused_angle=True)

    def draw(shape, *, generator, device, dtype, **kwargs):
        return stream(shape, device=device, dtype=dtype)

    pipeline_sd.randn_tensor = scheduling_dpmsolver_multistep.randn_tensor = draw
    for block in pipeline.unet.modules():
        if isinstance(block, (CustomAttention, CustomJointAttention)):
            block.set_use_memory_efficient_attention_xformers(True)
    pipeline.vae.enable_slicing()
    pipeline.depth_vae.enable_slicing()
