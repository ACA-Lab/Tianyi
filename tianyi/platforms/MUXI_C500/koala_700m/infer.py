"""Generate images with KOALA 700M on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

from tianyi.models.koala_700m import infer


def project(x, weight):
    # Round the product to FP16 before adding the bias on C500.
    tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.autocast("cuda", enabled=False):
            return F.linear(x.float(), weight.float()).half()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32


def conv3x3(layer, x):
    stride = layer.stride
    patches = F.unfold(x, 3, padding=1, stride=stride)
    y = project(patches.transpose(1, 2), layer.weight.flatten(1))
    height, width = x.shape[-2:]
    y = y.transpose(1, 2).reshape(
        len(x), layer.out_channels, height // stride[0], width // stride[1]
    )
    return y.contiguous() + layer.bias[None, :, None, None]


def clip_projection(layer, x):
    return project(x, layer.weight) + layer.bias


def layer_norm(layer, x):
    return F.layer_norm(
        x.half().float(),
        layer.normalized_shape,
        layer.weight.float(),
        layer.bias.float(),
        layer.eps,
    ).half()


def export_hidden_states(module, args, output):
    output.hidden_states = tuple(x.half() for x in output.hidden_states)
    return output


def load_pipeline(config):
    torch.set_num_threads(8)
    pipe = infer.load_pipeline(
        {**config, "load_options": {**config["load_options"], "add_watermarker": False}}
    )
    # CLIP-G carries FP32 residuals between FP16 normalization boundaries.
    encoder = pipe.text_encoder_2
    layers = encoder.text_model.encoder.layers
    layers[0].register_forward_pre_hook(lambda _, args: (args[0].float(), *args[1:]))
    for layer in layers:
        attn = layer.self_attn
        for projection in (attn.q_proj, attn.k_proj, attn.v_proj):
            projection.forward = partial(clip_projection, projection)
    for module in encoder.text_model.modules():
        if isinstance(module, torch.nn.LayerNorm):
            module.forward = partial(layer_norm, module)
    encoder.register_forward_hook(export_hidden_states)

    for layer in pipe.unet.modules():
        if (
            isinstance(layer, torch.nn.Conv2d)
            and layer.kernel_size == (3, 3)
            and layer.bias is not None
        ):
            layer.forward = partial(conv3x3, layer)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
