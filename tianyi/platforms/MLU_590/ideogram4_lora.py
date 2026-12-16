"""Run Ideogram 4 FP8 with a BF16 LoRA on MLU590."""

from copy import deepcopy
from unittest.mock import patch

import torch
from ideogram4.quantized_loading import Fp8Linear
from ideogram4.scheduler import LogitNormalSchedule

from tianyi.models.ideogram4_native import run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision

native_randn = torch.randn
native_schedule = LogitNormalSchedule.__call__


def initial_noise(*shape, **kwargs):
    native = native_randn(*shape, **kwargs)
    generator = kwargs.get("generator")
    if generator is None or native.device.type != "mlu":
        return native
    noise, _ = normal_noise(
        generator.initial_seed(), native.numel(), positive_radius=True
    )
    return torch.from_numpy(noise).reshape_as(native).to(native.device)


def schedule(self, t):
    # The schedule evaluates the inverse normal CDF in FP64.
    return native_schedule(self, t.cpu()).to(t.device)


def cpu_rotary(module):
    # Evaluate the original high-offset positions before moving cos/sin to MLU.
    host = deepcopy(module).cpu()

    def forward(position_ids):
        return tuple(t.to(position_ids.device) for t in host(position_ids.cpu()))

    module.forward = forward


def place_pipeline(pipe):
    device = torch.device("mlu:0")
    networks = (
        pipe.conditional_transformer,
        pipe.unconditional_transformer,
        pipe.text_encoder,
        pipe.autoencoder,
    )
    for network in networks:
        for layer in network.modules():
            if isinstance(layer, Fp8Linear):
                # Expand E4M3 on the host. Fp8Linear still applies its per-row scales.
                layer.weight = layer.weight.to(layer.compute_dtype)
    for network in networks:
        network.to(device).eval()
    pipe.device = device
    pipe.latent_shift = pipe.latent_shift.to(device)
    pipe.latent_scale = pipe.latent_scale.to(device)
    cpu_rotary(pipe.conditional_transformer.rotary_emb)
    cpu_rotary(pipe.unconditional_transformer.rotary_emb)


def run(config_path, description, attach):
    set_precision()

    def configure(pipe, config, sampling):
        attach(pipe, config, sampling)
        place_pipeline(pipe)

    with (
        patch.object(LogitNormalSchedule, "__call__", schedule),
        patch.object(torch, "randn", initial_noise),
    ):
        run_cli(config_path, description, configure, device="cpu")
