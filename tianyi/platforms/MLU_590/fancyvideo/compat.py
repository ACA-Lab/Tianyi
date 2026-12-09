"""Compatibility imports for the archived FancyVideo source on the MLU image."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
import types

import torch


def _install_optional_module_stubs() -> None:
    # LongCLIP imports the old pkg_resources.packaging alias. Current setuptools
    # exposes the same packaging module at top level.
    import packaging
    import pkg_resources

    if not hasattr(pkg_resources, "packaging"):
        pkg_resources.packaging = packaging

    # decord is imported for the author's video-extension branch. This entry is
    # text-to-video and never calls VideoReader. Keep that unused branch loud.
    if importlib.util.find_spec("decord") is None:
        decord = types.ModuleType("decord")
        decord.__spec__ = importlib.machinery.ModuleSpec(
            "decord", loader=None, is_package=False
        )

        class VideoReader:
            def __init__(self, *args, **kwargs):
                raise RuntimeError("decord VideoReader is unavailable; unused in t2v")

        decord.VideoReader = VideoReader
        sys.modules["decord"] = decord

    # The original A100 environment had no Transformer Engine LoRA path.
    if "transformer_engine" not in sys.modules:
        te = types.ModuleType("transformer_engine")
        te.__path__ = []
        te.__spec__ = importlib.machinery.ModuleSpec(
            "transformer_engine", loader=None, is_package=True
        )
        sys.modules["transformer_engine"] = te

    # CV-VAE calls xformers only for memory_efficient_attention. The archived
    # MLU adaptation maps the same Q/K/V call to MLU SDPA.
    xformers = types.ModuleType("xformers")
    xformers.__path__ = []
    xformers.__spec__ = importlib.machinery.ModuleSpec(
        "xformers", loader=None, is_package=True
    )
    xformers.__version__ = "0.0.21"
    ops = types.ModuleType("xformers.ops")
    ops.__spec__ = importlib.machinery.ModuleSpec("xformers.ops", loader=None)

    def memory_efficient_attention(query, key, value, attn_bias=None, op=None):
        assert query.device.type == "mlu", query.device
        return torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=attn_bias
        )

    ops.memory_efficient_attention = memory_efficient_attention
    xformers.ops = ops
    sys.modules["xformers"] = xformers
    sys.modules["xformers.ops"] = ops


def install() -> None:
    _install_optional_module_stubs()

    import diffusers.models.attention as attention
    import diffusers.models.modeling_utils as modeling_utils
    import diffusers.pipelines.pipeline_utils as pipeline_utils
    from diffusers.models.attention_processor import Attention
    from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
    from diffusers.models.autoencoders.vae import (
        DecoderOutput,
        DiagonalGaussianDistribution,
    )
    from diffusers.models.modeling_outputs import AutoencoderKLOutput

    class LegacyCrossAttention(Attention):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._slice_size = None
            self._use_memory_efficient_attention_xformers = False

        def reshape_heads_to_batch_dim(self, tensor):
            return self.head_to_batch_dim(tensor)

        def reshape_batch_dim_to_heads(self, tensor):
            return self.batch_to_head_dim(tensor)

        def _attention(self, query, key, value, attention_mask=None):
            scores = self.get_attention_scores(query, key, attention_mask)
            return self.batch_to_head_dim(torch.bmm(scores, value))

        def _sliced_attention(
            self, query, key, value, sequence_length, dim, attention_mask=None
        ):
            return self._attention(query, key, value, attention_mask)

    attention.CrossAttention = LegacyCrossAttention
    sys.modules.setdefault("diffusers.modeling_utils", modeling_utils)
    sys.modules.setdefault("diffusers.pipeline_utils", pipeline_utils)

    vae_module = types.ModuleType("diffusers.models.vae")
    vae_module.DiagonalGaussianDistribution = DiagonalGaussianDistribution
    vae_module.DecoderOutput = DecoderOutput
    vae_module.AutoencoderKLOutput = AutoencoderKLOutput
    vae_module.AutoencoderKL = AutoencoderKL
    sys.modules.setdefault("diffusers.models.vae", vae_module)


def patch_peft_conv2d() -> None:
    """Restore the archived call signature using PEFT's ordinary LoRA math."""
    from peft import LoraConfig
    from peft.tuners.lora import layer

    original = layer.Conv2d

    class CompatibleConv2d(original):
        def __init__(
            self,
            base_layer,
            adapter_name,
            r: int = 0,
            lora_alpha: int = 1,
            **kwargs,
        ):
            config = LoraConfig(
                r=r,
                lora_alpha=lora_alpha,
                lora_dropout=0.0,
                bias="none",
                use_rslora=False,
                use_dora=False,
            )
            super().__init__(
                base_layer,
                adapter_name,
                config,
                r=r,
                lora_alpha=lora_alpha,
            )

    layer.Conv2d = CompatibleConv2d
