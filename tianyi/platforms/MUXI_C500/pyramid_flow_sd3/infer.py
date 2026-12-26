"""Generate Pyramid-Flow SD3 videos on MetaX C500."""

from pathlib import Path
from types import SimpleNamespace

import torch
from pyramid_dit import pyramid_dit_for_video_gen_pipeline as pipeline
from pyramid_dit.mmdit_modules import modeling_mmdit_block
from torch.nn import functional as F

from tianyi.models.pyramid_flow_sd3 import infer
from tianyi.models.pyramid_video import ProjectedPyramidFlow, run_cli
from tianyi.platforms.MUXI_C500.pyramid_flow_miniflux.infer import temporal_attention
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def resize_noise(x, *, size, mode):
    if mode != "bilinear":
        return F.interpolate(x, size=size, mode=mode)
    # The two initial 2x reductions pair horizontal neighbours before rounding.
    x = x.float()
    top = x[:, :, ::2, ::2] + x[:, :, ::2, 1::2]
    bottom = x[:, :, 1::2, ::2] + x[:, :, 1::2, 1::2]
    return (top + bottom) * 0.25


class PyramidSD3(ProjectedPyramidFlow):
    def prepare_latents(self, *args, **kwargs):
        # Advance the device generator before substituting the first draw.
        native = super().prepare_latents(*args, **kwargs)
        noise = normal(torch.cuda.initial_seed(), native.numel())
        return torch.from_numpy(noise).reshape_as(native).bfloat16().to(native.device)

    def generate(self, **kwargs):
        pipeline.F = SimpleNamespace(interpolate=resize_noise)
        try:
            return super().generate(**kwargs)
        finally:
            pipeline.F = F
            modeling_mmdit_block.F = F

    def generate_one_unit(self, *args, is_first_frame, **kwargs):
        pipeline.F = F
        if not is_first_frame:
            modeling_mmdit_block.F = SimpleNamespace(
                pad=F.pad, scaled_dot_product_attention=temporal_attention
            )
        return super().generate_one_unit(*args, is_first_frame=is_first_frame, **kwargs)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_cli(Path(infer.__file__).with_name("config.json"), PyramidSD3)
