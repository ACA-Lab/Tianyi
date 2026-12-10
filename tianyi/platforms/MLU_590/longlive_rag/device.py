"""Bind the LongLive-RAG kernels to MLU590."""

import math
import sys
from types import ModuleType, SimpleNamespace

import torch
import torch_mlu  # noqa: F401


def prepare_source(source, device):
    sys.path.insert(0, str(source))
    sys.modules["transformer_engine"] = None
    for name, path in (
        ("wan", source / "wan"),
        ("wan.modules", source / "wan/modules"),
    ):
        package = ModuleType(name)
        package.__path__ = [str(path)]
        package.__package__ = name
        sys.modules[name] = package

    # Only the author pipeline's unused memory helpers import CUDA eagerly.
    memory = ModuleType("utils.memory")
    memory.gpu = device
    memory.get_cuda_free_memory_gb = lambda *_args, **_kwargs: 0.0
    memory.log_gpu_memory = lambda *_args, **_kwargs: None
    memory.move_model_to_device_with_memory_preservation = (
        lambda model, target_device, **_kwargs: model.to(target_device)
    )
    memory.DynamicSwapInstaller = SimpleNamespace(
        install_model=lambda *_args, **_kwargs: None
    )
    sys.modules["utils.memory"] = memory


def install_kernels():
    import torch_mlu_ops
    from wan.modules import causal_model_latentmem, model

    def attention(
        q,
        k,
        v,
        softmax_scale=None,
        q_scale=None,
        causal=False,
        dtype=torch.bfloat16,
        **_,
    ):
        if q_scale is not None:
            q = q * q_scale
        output = torch_mlu_ops.sage_attn(
            q=q,
            k=k,
            v=v,
            cu_seq_lens_q=None,
            cu_seq_lens_kv=None,
            max_seq_len_q=q.shape[1],
            max_seq_len_kv=k.shape[1],
            is_causal=causal,
            compute_dtype=dtype,
            softmax_scale=float(softmax_scale)
            if softmax_scale is not None
            else 1 / math.sqrt(q.shape[-1]),
        )
        return output.reshape(q.shape[0], q.shape[1], q.shape[2], v.shape[-1]).type_as(
            v
        )

    original_rope = model.rope_apply
    original_causal_rope = causal_model_latentmem.causal_online_rope
    original_sinusoidal = model.sinusoidal_embedding_1d

    # Preserve the author's float64 and complex128 operations on the CPU.
    def rope(x, grid_sizes, freqs):
        return original_rope(x.cpu(), grid_sizes.cpu(), freqs).to(x.device)

    def causal_rope(x, grid_sizes, freqs, start_frame=0, relative_frame_indices=None):
        indices = (
            relative_frame_indices.cpu() if relative_frame_indices is not None else None
        )
        return original_causal_rope(
            x.cpu(), grid_sizes.cpu(), freqs, start_frame, indices
        ).to(x.device)

    def sinusoidal(dim, position):
        return (
            original_sinusoidal(dim, position.cpu())
            .to(torch.bfloat16)
            .to(position.device)
        )

    causal_model_latentmem.attention = model.flash_attention = attention
    causal_model_latentmem.causal_online_rope = causal_rope
    causal_model_latentmem.rope_apply = model.rope_apply = rope
    causal_model_latentmem.sinusoidal_embedding_1d = sinusoidal
