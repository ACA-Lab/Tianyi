"""Generate Pyramid-Flow MiniFlux videos on MetaX C500."""

from pathlib import Path
from types import SimpleNamespace

import torch
from pyramid_dit.flux_modules import modeling_flux_block
from torch.nn import functional as F

from tianyi.models.pyramid_flow_miniflux import infer
from tianyi.models.pyramid_video import ProjectedPyramidFlow, run_cli


@torch.autocast("cuda", enabled=False)
def temporal_attention(query, key, value, *, attn_mask, dropout_p, is_causal):
    output = torch.empty_like(query)
    key = key.float().transpose(-2, -1)
    value = value.float()
    scale = query.size(-1) ** -0.5
    for start in range(0, query.size(2), 512):
        rows = slice(start, start + 512)
        scores = (query[:, :, rows].float() @ key) * scale
        scores.masked_fill_(~attn_mask[:, :, rows], -torch.inf)
        output[:, :, rows] = scores.softmax(-1) @ value
    return output


class MiniFlux(ProjectedPyramidFlow):
    def generate_one_unit(self, *args, is_first_frame, **kwargs):
        # Only continuation units need FP32 attention over the growing frame history.
        if not is_first_frame:
            modeling_flux_block.F = SimpleNamespace(
                pad=F.pad, scaled_dot_product_attention=temporal_attention
            )
        try:
            return super().generate_one_unit(
                *args, is_first_frame=is_first_frame, **kwargs
            )
        finally:
            modeling_flux_block.F = F


if __name__ == "__main__":
    run_cli(Path(infer.__file__).with_name("config.json"), MiniFlux)
