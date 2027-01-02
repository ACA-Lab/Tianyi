"""Generate images with SDXL PaperCutouts DreamBooth on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F

from tianyi.models.sdxl_paper_cutouts import infer
from tianyi.platforms.MUXI_C500._sd15_projections import project


def project_rows(layer, x, *, count, rows, columns):
    if (
        x.dtype != torch.float16
        or not x.is_contiguous()
        or x.numel() != count * layer.in_features
    ):
        return F.linear(x, layer.weight, layer.bias)
    if layer.bias is not None:
        return project(layer, x, rows=rows, columns=columns)

    # The rank-eight LoRA uses the full input width in each block.
    values = x.view(count, layer.in_features)
    blocks = [F.linear(block, layer.weight) for block in values.split(rows)]
    return torch.cat(blocks).view(*x.shape[:-1], layer.out_features)


def load_pipeline(config):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    pipe = infer.load_pipeline(config)
    for component in (pipe.text_encoder_2, pipe.unet):
        for name, layer in component.named_modules():
            if type(layer) is not torch.nn.Linear:
                continue
            shape = (layer.in_features, layer.out_features)
            if layer.bias is None:
                if component is not pipe.unet or shape != (5120, 8):
                    continue
                count, rows, columns = 512, 64, 8
            elif shape == (640, 640):
                count, rows, columns = 2048, 2048, 672
            elif name.endswith(".mlp.fc2.base_layer") and shape == (5120, 1280):
                count, rows, columns = 77, 77, 800
            elif name.endswith(".time_emb_proj") or name in (
                "time_embedding.linear_2",
                "add_embedding.linear_2",
            ):
                count, rows, columns = 2, 8, 128
            else:
                continue
            layer.forward = partial(
                project_rows, layer, count=count, rows=rows, columns=columns
            )
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
