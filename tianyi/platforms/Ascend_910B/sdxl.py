"""Generate images with Stable Diffusion and SDXL on Ascend 910B."""

from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
from types import MethodType
from unittest.mock import patch

import torch
from diffusers.models.activations import GEGLU

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_noise, start_generator
from tianyi.platforms.Ascend_910B.ddpm_noise import Philox
from tianyi.platforms.Ascend_910B.device import use_fp32


def gelu(x):
    # The fused NPU kernel approximates GELU. Evaluate the gate in FP32.
    z = x.float()
    return (0.5 * z * (1 + torch.erf(z * 0.7071067811865476))).to(x.dtype)


def geglu(layer, hidden_states, *args, **kwargs):
    value, gate = layer.proj(hidden_states).chunk(2, dim=-1)
    return value * gelu(gate)


def use_exact_geglu(unet):
    for layer in unet.modules():
        if isinstance(layer, GEGLU):
            layer.forward = MethodType(geglu, layer)


def quick_gelu(x):
    product = (x.float() * 1.702).to(x.dtype)
    return x * torch.sigmoid(product.float()).to(x.dtype)


def use_quick_gelu(text_encoder):
    from transformers.activations import QuickGELUActivation

    for layer in text_encoder.modules():
        if isinstance(layer, QuickGELUActivation):
            layer.forward = quick_gelu


def use_clip_activations(pipe):
    from transformers.activations import GELUActivation

    use_quick_gelu(pipe.text_encoder)
    for layer in pipe.text_encoder_2.modules():
        if isinstance(layer, GELUActivation):
            layer.forward = gelu


def load_scaled_lora(config, device):
    from tianyi.models.diffusion_lora import load_pipeline

    pipe = load_pipeline(config, device=device)
    pipe.set_adapters(
        pipe.get_active_adapters(), adapter_weights=[config["lora_scale"]]
    )
    return pipe


def main(
    name,
    loader,
    *,
    exact_geglu=True,
    scheduler_module=None,
    latent_dtype=torch.float16,
    draws_per_step=2,
):
    use_fp32()
    torch.set_num_threads(4)
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    worker = None

    def load_pipeline(config):
        pipe = loader(config, device="npu:0")
        if exact_geglu:
            use_exact_geglu(pipe.unet)
        return pipe

    @torch.inference_mode()
    def generate(pipe, prompt, *, seed, generator_device, **sampling):
        nonlocal worker
        scale = pipe.vae_scale_factor
        for axis in ("height", "width"):
            if sampling.get(axis) is None:
                sampling[axis] = pipe.default_sample_size * scale
        shape = (1, 4, sampling["height"] // scale, sampling["width"] // scale)
        if generator_device == "cpu":
            if worker is None:
                worker = stack.enter_context(start_generator())
            latents = cpu_noise(worker, seed, shape, latent_dtype).to("npu:0")

            def draw(shape, *, device, dtype, **kwargs):
                return cpu_noise(worker, None, shape, dtype).to(device)
        else:
            # KDPM2 can draw twice per step in addition to the initial latent.
            draw = Philox(
                seed, 1 + draws_per_step * sampling["num_inference_steps"]
            ).draw
            latents = draw(shape, device="npu:0", dtype=latent_dtype)

        scheduler = scheduler_module or import_module(type(pipe.scheduler).__module__)
        # Deterministic schedulers such as DEIS never draw noise during a step.
        with patch.object(scheduler, "randn_tensor", draw, create=True):
            return pipe(prompt=prompt, latents=latents, **sampling).images[0]

    with ExitStack() as stack:
        run_cli(load_pipeline, config, __doc__, generate=generate)
