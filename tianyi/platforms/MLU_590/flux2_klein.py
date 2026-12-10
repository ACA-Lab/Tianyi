"""Keep FLUX.2's FP64 rotary tables on a backend that supports FP64 arange."""

from diffusers.models.transformers.transformer_flux2 import Flux2PosEmbed

native_positions = Flux2PosEmbed.forward


def cpu_positions(position_embed, ids):
    if ids.device.type != "mlu":
        return native_positions(position_embed, ids)
    values = native_positions(position_embed, ids.cpu())
    return tuple(value.to(ids.device) for value in values)


def use_cpu_positions():
    Flux2PosEmbed.forward = cpu_positions
