"""Animate three sketches with SparseCtrl on Ascend 910B."""

from unittest.mock import patch

from diffusers.pipelines.animatediff import (
    pipeline_animatediff_sparsectrl as sparsectrl,
)

from ..device import use_fp32
from ..vincie_3b.sampling import noise_tensor


def initial_noise(shape, generator, device, dtype, layout=None):
    return noise_tensor(generator.initial_seed(), shape, device=device, dtype=dtype)


def run(main):
    use_fp32()
    # DEIS only draws noise once, before the first denoising step.
    with patch.object(sparsectrl, "randn_tensor", initial_noise):
        main(device="npu:0", generator_device="cpu")


if __name__ == "__main__":
    from tianyi.models.animatediff_sparsectrl_scribble.infer import main

    run(main)
