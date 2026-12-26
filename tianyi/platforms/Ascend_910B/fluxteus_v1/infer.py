import torch

from tianyi.platforms.Ascend_910B.comfy_flux import main


def convert_fp8(weights):
    # Ascend 910B cannot cast E4M3FN weights on device.
    for key, tensor in weights.items():
        if tensor.dtype == torch.float8_e4m3fn:
            weights[key] = tensor.bfloat16()


def load_checkpoint(graph):
    from tianyi.models.comfy_flux_nodes.flux_nodes import (
        BF16FluxCheckpoint,
        OffloadedVAEDecode,
    )

    model, clip, vae = BF16FluxCheckpoint().load(
        **graph["1"]["inputs"], convert_weights=convert_fp8
    )
    return model, clip, vae, OffloadedVAEDecode()


if __name__ == "__main__":
    main("fluxteus_v1", load_checkpoint)
