"""Generate images with the original UltraFlux model on MLU590."""

import sys
from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from ultraflux import pipeline_flux
from ultraflux.transformer_flux import FluxPosEmbed

from tianyi.models.text_to_image import run_cli
from tianyi.models.ultraflux_v1.infer import load_pipeline

native_positions = FluxPosEmbed.forward


def cpu_positions(embedder, ids):
    if ids.device.type != "mlu":
        return native_positions(embedder, ids)
    return tuple(
        value.to(ids.device) for value in native_positions(embedder, ids.cpu())
    )


@torch.no_grad()
def prepare_pipeline(pipe):
    for component in (
        pipe.text_encoder,
        pipe.text_encoder_2,
        pipe.transformer,
        pipe.vae,
    ):
        for parameter in component.parameters():
            parameter.data = parameter.data.clone()


def main():
    # Load the same scheduler source used by the archived A100 entry.
    spec = spec_from_file_location(
        "diffusers.schedulers.ultraflux_flow_match",
        "/opt/tianyi/ultraflux/scheduling_flow_match_euler_discrete.py",
    )
    scheduler = module_from_spec(spec)
    sys.modules[spec.name] = scheduler
    spec.loader.exec_module(scheduler)
    pipeline_flux.FlowMatchEulerDiscreteScheduler = (
        scheduler.FlowMatchEulerDiscreteScheduler
    )
    FluxPosEmbed.forward = cpu_positions
    config = Path(__file__).resolve().parents[3] / "models/ultraflux_v1/config.json"
    run_cli(
        partial(
            load_pipeline,
            offload_device="mlu",
            prepare_pipeline=prepare_pipeline,
            scheduler_class=scheduler.FlowMatchEulerDiscreteScheduler,
        ),
        config,
        __doc__,
    )


if __name__ == "__main__":
    main()
