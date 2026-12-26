"""Use the Nunchaku FLUX V2 graph with CenKreChro's BF16 rounding order."""

import torch

from tianyi.platforms.MUXI_C500.cenkrechro_svdq import ops
from tianyi.platforms.MUXI_C500.cenkrechro_svdq.offload import offload_blocks
from tianyi.platforms.MUXI_C500.nunchaku_flux_fill import transformer


class CenKreChroTransformer:
    @staticmethod
    def from_pretrained(path, *, device, torch_dtype, offload):
        model = transformer.FluxTransformer.from_pretrained(
            path, device="cpu", torch_dtype=torch_dtype
        )
        position = model.pos_embed.forward

        def embed(ids):
            # The original rotary table uses FP64 trigonometry.
            return position(ids.cpu()).to(ids.device)

        model.pos_embed.forward = embed
        if offload:
            offload_blocks(model, device)
            return model
        return model.to(device)


def install():
    transformer.install()
    import nunchaku
    from nunchaku.models import attention
    from nunchaku.models.attention_processors import flux
    from nunchaku.models.linear import AWQW4A16Linear, SVDQW4A4Linear
    from nunchaku.models.transformers import transformer_flux_v2

    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    transformer.ops.prepare_awq = ops.prepare_awq
    SVDQW4A4Linear.forward = ops.svdq_forward
    AWQW4A16Linear.forward = ops.awq_forward
    attention.fused_gelu_mlp = transformer_flux_v2.fused_gelu_mlp = ops.gelu_mlp
    flux.fused_qkv_norm_rottary = ops.qkv_rotary
    nunchaku.NunchakuFluxTransformer2dModel = CenKreChroTransformer
