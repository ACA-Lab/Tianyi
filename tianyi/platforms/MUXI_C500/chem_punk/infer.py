"""Generate images with the ChemPunk embedding on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

from tianyi.models.chem_punk import infer
from tianyi.platforms.MUXI_C500.kipaki_egyptian_scifi.infer import spatial_layers


def conv3x3(layer, x, *, memory_format):
    patches = F.unfold(x.float(), 3, padding=layer.padding, stride=layer.stride)
    output = layer.weight.float().flatten(1) @ patches
    output = output + layer.bias.float().view(1, -1, 1)
    height, width = x.shape[-2:]
    output = output.view(
        len(x), layer.out_channels, height // layer.stride[0], width // layer.stride[1]
    )
    return output.half().contiguous(memory_format=memory_format)


def load_pipeline(config, *, memory_format=torch.channels_last):
    pipe = infer.load_pipeline({**config, "base_weight_format": "safetensors"})
    model = pipe.text_encoder
    model.config._attn_implementation = "eager"
    # Pass the causal mask to each CLIP attention layer on C500.
    mask = torch.full((77, 77), torch.finfo(model.dtype).min, dtype=model.dtype)
    mask = mask.triu(1)[None, None].to(model.device)

    def apply_mask(module, args, kwargs):
        kwargs["causal_attention_mask"] = mask
        return args, kwargs

    for layer in model.text_model.encoder.layers:
        layer.self_attn.config._attn_implementation = "eager"
        layer.self_attn.register_forward_pre_hook(apply_mask, with_kwargs=True)
    for layer in spatial_layers(pipe.unet):
        layer.forward = partial(conv3x3, layer, memory_format=memory_format)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
