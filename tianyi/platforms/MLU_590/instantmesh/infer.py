"""Generate six views and reconstruct a vertex-colored mesh on MLU590."""

from unittest.mock import patch

import torch

from tianyi.platforms.MLU_590.philox_scalar import draw_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def configure():
    prepare_runtime()
    from diffusers.utils import import_utils

    import_utils._xformers_available = False
    torch.mlu.set_device(0)


def generate_views(pipe, image, seed, steps):
    from tianyi.models.instantmesh.infer import generate_views as render

    draws = 0

    def remap(native):
        nonlocal draws
        if native.device.type != "mlu":
            return native
        noise = draw_noise(seed, draws, native.numel()).astype("float16")
        draws += 1
        # Keep the channels-last strides of the reference latents.
        return native.copy_(torch.from_numpy(noise).view_as(native))

    randn, randn_like = torch.randn, torch.randn_like
    with (
        patch.object(torch, "randn", lambda *a, **kw: remap(randn(*a, **kw))),
        patch.object(torch, "randn_like", lambda *a, **kw: remap(randn_like(*a, **kw))),
    ):
        views = render(pipe, image, seed, steps)
    # Two VAE posterior samples, then one reference noise draw at each step.
    if draws != steps + 2:
        raise RuntimeError(f"Expected {steps + 2} device noise draws, got {draws}")
    return views


if __name__ == "__main__":
    configure()
    from tianyi.models.instantmesh.infer import main

    main(device="mlu:0", view_generator=generate_views)
