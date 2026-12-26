"""Run the 480p ToonComposer pipeline on MetaX C500."""

from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

import torch
import torch.nn.functional as F
from einops import rearrange

from tianyi.models.tooncomposer import infer
from tianyi.platforms.MUXI_C500._matmul import matmul


@contextmanager
def disable_tf32():
    matmul_flags = torch.backends.cuda.matmul
    cudnn = torch.backends.cudnn
    previous = matmul_flags.allow_tf32, cudnn.allow_tf32
    try:
        matmul_flags.allow_tf32 = cudnn.allow_tf32 = False
        yield
    finally:
        matmul_flags.allow_tf32, cudnn.allow_tf32 = previous


def text_projection():
    # The first block sees the same text at every denoising step.
    previous = projected = None

    def project(layer, inputs, output):
        nonlocal previous, projected
        text = inputs[0].detach().cpu().bfloat16()
        if previous is None or not torch.equal(text, previous):
            weight = layer.weight.detach().cpu().bfloat16()
            bias = layer.bias.detach().cpu().bfloat16()
            projected = (matmul(text[0], weight.T) + bias.float()).bfloat16()
            previous = text
        return projected.unsqueeze(0).to(output.device)

    return project


def project_condition(layer, video):
    # Reduce all 24 channels of each 1 x 2 x 2 patch before rounding to BF16.
    patches = rearrange(
        video.bfloat16(), "b c t (h i) (w j) -> (b t h w) (c i j)", i=2, j=2
    )
    weight = layer.weight.to(video.device, torch.bfloat16).flatten(1)
    bias = layer.bias.to(video.device, torch.bfloat16)
    with disable_tf32(), torch.autocast("cuda", enabled=False):
        values = F.linear(patches.float(), weight.float(), bias.float())
    bits = values.contiguous().view(torch.int32)
    rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).short().view(torch.bfloat16)
    b, _, t, h, w = video.shape
    return rounded.view(b, t, h // 2, w // 2, -1).permute(0, 4, 1, 2, 3).contiguous()


def convolve(conv, x, weight, bias, *args, **kwargs):
    with torch.autocast("cuda", enabled=False):
        bias = None if bias is None else bias.float()
        return conv(
            x.bfloat16().float(), weight.float(), bias, *args, **kwargs
        ).bfloat16()


def encode(vae_encode, *args, **kwargs):
    # Only the source and sketch encoders need FP32 accumulation.
    with (
        patch.object(F, "conv2d", partial(convolve, F.conv2d)),
        patch.object(F, "conv3d", partial(convolve, F.conv3d)),
        disable_tf32(),
    ):
        return vae_encode(*args, **kwargs)


def load_model(load, device):
    model = load(device)
    pipe = model.pipe
    attention = pipe.dit.blocks[0].cross_attn
    attention.k.register_forward_hook(text_projection())
    attention.v.register_forward_hook(text_projection())
    embedding = pipe.dit.sequence_cond_patch_embedding
    embedding.forward = partial(
        project_condition, getattr(embedding, "module", embedding)
    )
    pipe.vae.encode = partial(encode, pipe.vae.encode)
    return model


if __name__ == "__main__":
    with patch.object(infer, "load_model", partial(load_model, infer.load_model)):
        infer.main()
