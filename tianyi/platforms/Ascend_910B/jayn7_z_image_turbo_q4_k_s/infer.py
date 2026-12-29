"""Generate images with the Q4_K_S Z-Image-Turbo checkpoint on Ascend 910B."""

from pathlib import Path
from types import MethodType

import torch
from diffusers.quantizers.gguf.utils import GGUFLinear, dequantize_gguf_tensor

from tianyi.models.jayn7_z_image_turbo_q4_k_s import infer
from tianyi.models.text_to_image import run_cli
from tianyi.models.z_image_checkpoint import load_checkpoint
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise


def linear(layer, inputs):
    # Unpack each fixed weight once on the CPU, before the first NPU matmul.
    if not hasattr(layer, "_npu_weight"):
        weight = dequantize_gguf_tensor(layer.weight.cpu()).to(layer.compute_dtype)
        layer._npu_weight = weight.to(inputs.device)
    bias = layer.bias.to(layer.compute_dtype) if layer.bias is not None else None
    return torch.nn.functional.linear(inputs, layer._npu_weight, bias)


def load_pipeline(config):
    torch.set_num_threads(4)
    pipe = load_checkpoint(config)
    for layer in pipe.transformer.modules():
        if isinstance(layer, GGUFLinear):
            layer.forward_native = MethodType(linear, layer)
    pipe.enable_model_cpu_offload(device="npu:0")
    return pipe


@torch.inference_mode()
def generate(pipe, prompt, *, seed, generator_device, **sampling):
    latents = sfu_noise(
        (1, 16, sampling["height"] // 8, sampling["width"] // 8),
        generator=torch.Generator().manual_seed(seed),
        device="npu:0",
        dtype=torch.float32,
    )
    return pipe(prompt=prompt, latents=latents, **sampling).images[0]


if __name__ == "__main__":
    use_fp32()
    config = Path(infer.__file__).with_name("config.json")
    run_cli(load_pipeline, config, __doc__, generate=generate)
