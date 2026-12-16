"""Use LCM noise from the A100 stream and reflect the VAE borders on MLU."""

import torch
from torch.nn import functional as F

from tianyi.platforms.MLU_590.comfy_ltx_legacy import prepare_ltx
from tianyi.platforms.MLU_590.comfy_z_image_server import run


def reflect_3d(x, padding):
    # PyTorch lists padding from the last dimension inward, excluding edge pixels.
    for dim, left, right in zip((4, 3, 2), padding[::2], padding[1::2]):
        if not (left or right):
            continue
        size = x.size(dim)
        before = [x.narrow(dim, i, 1) for i in range(left, 0, -1)]
        after = [x.narrow(dim, size - 2 - i, 1) for i in range(right)]
        x = torch.cat([*before, x, *after], dim=dim)
    return x


def prepare():
    from tianyi.platforms.MLU_590.ltx_ancestral import install_sampler

    prepare_ltx()
    install_sampler(name="sample_lcm")
    native = F.pad

    def pad(input, pad, mode="constant", value=None):
        if (
            mode == "reflect"
            and input.device.type == "mlu"
            and input.ndim == 5
            and len(pad) == 6
        ):
            return reflect_3d(input, pad)
        return native(input, pad, mode, value)

    F.pad = pad


if __name__ == "__main__":
    run(prepare, convolution_tf32=False)
