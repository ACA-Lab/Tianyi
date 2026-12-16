"""Generate four-step T2V-Turbo MS clips on MLU590."""

from unittest.mock import patch

import torch
from diffusers.utils.torch_utils import randn_tensor
from pipeline import t2v_turbo_ms_pipeline
from scheduler import t2v_turbo_scheduler

from tianyi.models.t2v_turbo_ms.infer import main
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision


def run():
    set_precision()
    offset = 0

    def draw(shape, *, generator, device, dtype):
        nonlocal offset
        # The initial latent and all four scheduler draws share one stream.
        native = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        values, offset = normal_noise(torch.mlu.initial_seed(), native.numel(), offset)
        return torch.from_numpy(values.astype("float16")).reshape_as(native).to(device)

    with (
        patch.object(t2v_turbo_ms_pipeline, "randn_tensor", draw),
        patch.object(t2v_turbo_scheduler, "randn_tensor", draw),
    ):
        main(device="mlu:0", module="tianyi.platforms.MLU_590.t2v_turbo_ms.infer")


if __name__ == "__main__":
    run()
