"""Run the Nunchaku Qwen-Image INT4 kernels on MLU590."""

import torch

from tianyi.platforms.MLU_590.mit_svdq_int4_flux_fill.mlu_weight_layout import (
    unpack_awq_int4,
    unpack_int4_weight,
    unpack_lowrank,
    unpack_scale,
)
from tianyi.platforms.MLU_590.precision import set_precision


def prepare_weights(transformer, svd_class, awq_class):
    for module in transformer.modules():
        n = getattr(module, "out_features", None)
        k = getattr(module, "in_features", None)
        if isinstance(module, svd_class):
            weight = unpack_int4_weight(module.qweight)
            module.register_buffer(
                "int4_groups",
                weight.reshape(n, k // 64, 64).permute(1, 2, 0).contiguous(),
                persistent=False,
            )
            decoded = {
                "scales": unpack_scale(module.wscales, n, k // 64),
                "smooth": unpack_scale(module.smooth_factor, k, 1).reshape(k),
                "bias": unpack_scale(module.bias, n, 1).reshape(n)
                if module.bias is not None
                else None,
                "down": unpack_lowrank(module.proj_down, True).float(),
                "up": unpack_lowrank(module.proj_up, False).float(),
            }
            for name, value in decoded.items():
                module.register_buffer(f"decoded_{name}", value, persistent=False)
        elif isinstance(module, awq_class):
            module.register_buffer(
                "int4_weight", unpack_awq_int4(module.qweight, n, k), persistent=False
            )


def svd_linear(module, x, *, shift=0.0):
    flat = x.reshape(-1, x.shape[-1])
    adjusted = (flat + shift).bfloat16() if shift else flat
    grouped = (
        (adjusted.float() / module.decoded_smooth.float())
        .bfloat16()
        .reshape(flat.shape[0], -1, 64)
    )
    limit = 15.0 if shift else 7.0
    scale = grouped.abs().amax(-1).float() * (1.0 / limit)
    quantized = torch.nan_to_num(
        (grouped.float() * scale.reciprocal().unsqueeze(-1)).round(), nan=0.0
    ).clamp(0 if shift else -8, limit)
    quantized = quantized.transpose(0, 1).contiguous()
    scale = scale.bfloat16()
    acc = x.new_zeros((flat.shape[0], module.out_features))
    # Each 64-term INT4 dot is exact in FP32 before the ordered BF16 updates.
    for start in range(0, quantized.shape[0], 8):
        groups = slice(start, start + 8)
        dots = torch.bmm(quantized[groups], module.int4_groups[groups].float())
        for index, dot in enumerate(dots, start=start):
            factor = (
                scale[:, index, None] * module.decoded_scales[None, :, index]
            ).bfloat16()
            acc = torch.addcmul(acc, dot.bfloat16(), factor)
    if module.decoded_bias is not None:
        acc = acc + module.decoded_bias
    low = (flat.float() @ module.decoded_down.T).bfloat16()
    return (
        torch.addmm(acc.float(), low.float(), module.decoded_up.T)
        .bfloat16()
        .reshape(*x.shape[:-1], module.out_features)
    )


def svd_forward(self, x, output=None):
    result = svd_linear(self, x)
    if output is None:
        return result
    output.copy_(result.reshape_as(output))
    return output


def awq_forward(self, x):
    n, k = self.out_features, self.in_features
    groups = self.int4_weight.float().reshape(n, k // 64, 64)
    scale = self.wscales.T.unsqueeze(-1).expand_as(groups)
    zero = self.wzeros.T.unsqueeze(-1).expand_as(groups)
    weights = torch.addcmul(zero, groups, scale).bfloat16().reshape(n, k)
    rows = [
        (weights * row).bfloat16().float().sum(-1).bfloat16()
        for row in x.reshape(-1, k)
    ]
    result = torch.stack(rows).reshape(*x.shape[:-1], n)
    return result if self.bias is None else result + self.bias


def fused_gelu_mlp(x, fc1, fc2, pad_size=256):
    hidden = svd_linear(fc1, x).float()
    cube = (hidden * hidden) * hidden
    gelu = hidden * (0.5 + 0.5 * torch.tanh(0.79788456 * (hidden + 0.044715 * cube)))
    return svd_linear(fc2, gelu.bfloat16(), shift=0.171875)


def load_pipeline(config):
    from diffusers import QwenImagePipeline
    from diffusers.models.attention_dispatch import dispatch_attention_fn
    from diffusers.models.transformers import transformer_qwenimage as diffusers_qwen
    from huggingface_hub import hf_hub_download, snapshot_download
    from nunchaku.models import attention
    from nunchaku.models.attention_processors import qwenimage as nunchaku_attention
    from nunchaku.models.linear import AWQW4A16Linear, SVDQW4A4Linear
    from nunchaku.models.transformers import transformer_qwenimage as nunchaku_qwen

    from tianyi.models.nunchaku_qwen_edit import QwenTransformerWithTextLengths
    from tianyi.platforms.MLU_590.qwen_image_rope import install

    set_precision()
    torch.set_num_threads(4)
    install(diffusers_qwen)
    nunchaku_qwen.QwenEmbedRope = diffusers_qwen.QwenEmbedRope
    nunchaku_attention.apply_rotary_emb_qwen = diffusers_qwen.apply_rotary_emb_qwen
    nunchaku_attention.dispatch_attention_fn = dispatch_attention_fn
    SVDQW4A4Linear.forward = svd_forward
    AWQW4A16Linear.forward = awq_forward
    attention.fused_gelu_mlp = fused_gelu_mlp

    weight = hf_hub_download(**config["transformer"])
    transformer = QwenTransformerWithTextLengths.from_pretrained(
        weight, torch_dtype=torch.bfloat16
    )
    base = snapshot_download(
        **config["base"],
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "text_encoder/*",
            "tokenizer/*",
            "vae/*",
        ],
    )
    pipe = QwenImagePipeline.from_pretrained(
        base, transformer=transformer, torch_dtype=torch.bfloat16, local_files_only=True
    )
    prepare_weights(transformer, SVDQW4A4Linear, AWQW4A16Linear)
    pipe.enable_model_cpu_offload(gpu_id=0, device="mlu")
    return pipe
