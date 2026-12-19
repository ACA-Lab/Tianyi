"""Match the A100 initial latent in each SkyReels 540P worker."""

import torch
from torch.overrides import TorchFunctionMode

from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal
from tianyi.platforms.MUXI_C500.skyreels_v2_df_14b_540p_native.generate_video_df import (
    run_worker,
)


class InitialNoise(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        generator = kwargs.get("generator")
        if (
            func is not torch.randn
            or generator is None
            or args != (16, 25, 68, 120)
            or generator.get_offset()
        ):
            return func(*args, **kwargs)

        # Advance the native generator before replacing the first 97-frame latent.
        sample = func(*args, **kwargs)
        values = normal(generator.initial_seed(), sample.numel())
        return torch.from_numpy(values).reshape_as(sample).to(sample)


if __name__ == "__main__":
    with InitialNoise():
        run_worker("/opt/tianyi/skyreels/generate_video.py", query_size=512)
