"""Apply the two Upscale LoRAs and Lightning to Qwen-Image-Edit-2509."""

from hashlib import sha256

import torch

from tianyi.platforms.Ascend_910B.comfy_qwen import gguf_nodes, main
from tianyi.platforms.Ascend_910B.noise import sampler_noise


def cache_base_weights(decode):
    """Keep decoded matrices on the host between denoising steps."""
    weights = {}

    def cached(tensor, dtype=None, dequant_dtype=None):
        kind = getattr(tensor, "tensor_type", None)
        if (
            getattr(kind, "name", None) not in {"Q4_0", "Q4_K", "Q5_K", "Q6_K"}
            or len(tensor.tensor_shape) != 2
        ):
            return decode(tensor, dtype, dequant_dtype)

        raw = tensor.as_subclass(torch.Tensor).detach().contiguous().view(torch.uint8)
        key = (
            kind,
            tuple(tensor.tensor_shape),
            dtype,
            dequant_dtype,
            sha256(raw.cpu().numpy()).digest(),
        )
        if key not in weights:
            weight = decode(tensor, dtype, dequant_dtype)
            weights[key] = weight.to("cpu", copy=True)
            return weight

        # The GGUF loader applies LoRA patches in place after this call.
        return weights[key].to(tensor.device, copy=True)

    return cached


def nodes():
    from comfy.k_diffusion import sampling
    from gguf_nodes import ops

    sampling.default_noise_sampler = sampler_noise
    ops.dequantize_tensor = cache_base_weights(ops.dequantize_tensor)
    return gguf_nodes()


if __name__ == "__main__":
    main(
        "qwen_edit_2509_upscale_lora",
        ("4",),
        "16",
        prompt_node="7",
        seed_node="14",
        plugin=nodes,
    )
