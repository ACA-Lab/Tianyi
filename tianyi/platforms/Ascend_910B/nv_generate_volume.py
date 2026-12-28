"""Run NVIDIA MAISI with a single denoiser and VAE per Ascend process."""

from unittest.mock import patch

import torch
import torch.nn.functional as F
import torch_npu
from monai.data import MetaTensor
from monai.utils.enums import MetaKeys, SpaceKeys, TraceKeys

from scripts import diff_model_infer
from tianyi.models.nv_generate_volume import main


def attention(
    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None
):
    if attn_mask is not None or dropout_p or is_causal:
        raise ValueError("MAISI expects unmasked self-attention without dropout")
    return torch_npu.npu_fusion_attention(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        query.size(1),
        "BNSD",
        scale=scale if scale is not None else query.size(-1) ** -0.5,
        keep_prob=1.0,
    )[0]


def generate(description, variant, denoiser, autoencoder):
    loader = diff_model_infer.load_models
    models = None

    def load_once(args, device, logger):
        nonlocal models
        if models is None:
            models = loader(args, device, logger)
        return models

    with (
        torch.serialization.safe_globals([MetaTensor, MetaKeys, SpaceKeys, TraceKeys]),
        patch.object(diff_model_infer, "load_models", load_once),
        patch.object(F, "scaled_dot_product_attention", attention),
    ):
        main(description, variant, denoiser, autoencoder)
