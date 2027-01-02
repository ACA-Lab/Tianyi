"""FP16 operations for the SD 2.1 QR ControlNet pipeline."""

from functools import partial

import torch.nn.functional as F
from diffusers.models.resnet import ResnetBlock2D
from torch import nn

from tianyi.platforms.MUXI_C500._sd15_projections import project


def causal_attention(layer, hidden_states, **kwargs):
    batch, length, width = hidden_states.shape

    def project(projection):
        x = projection(hidden_states)
        return x.view(batch, length, layer.num_heads, layer.head_dim).transpose(1, 2)

    # CLIP uses only the triangular mask for these fixed-length inputs.
    x = F.scaled_dot_product_attention(
        project(layer.q_proj),
        project(layer.k_proj),
        project(layer.v_proj),
        is_causal=True,
        scale=layer.scale,
    )
    return layer.out_proj(x.transpose(1, 2).reshape(batch, length, width)), None


def split_bias(conv, x, weight, bias):
    # Round the convolution to FP16 before adding the bias.
    return conv(x, weight, None) + bias.view(1, -1, 1, 1)


def separate_bias(*layers):
    for layer in layers:
        layer._conv_forward = partial(split_bias, layer._conv_forward)


def spatial_norm(layer, x):
    # Flatten spatial positions into channels without changing group boundaries.
    pixels = x[0, 0].numel()
    return F.group_norm(
        x.reshape(x.shape[0], -1, 1),
        layer.num_groups,
        layer.weight.repeat_interleave(pixels),
        layer.bias.repeat_interleave(pixels),
        layer.eps,
    ).view_as(x)


def configure_norm(*layers):
    for layer in layers:
        # Keep Accelerate's CPU offload hooks around the new operation.
        target = "_old_forward" if hasattr(layer, "_hf_hook") else "forward"
        setattr(layer, target, partial(spatial_norm, layer))


def configure(pipe):
    for block in pipe.text_encoder.text_model.encoder.layers:
        attn = block.self_attn
        attn.forward = partial(causal_attention, attn)

    unet, control, vae = pipe.unet, pipe.controlnet, pipe.vae
    for layer in control.controlnet_cond_embedding.modules():
        if isinstance(layer, nn.Conv2d):
            separate_bias(layer)
    separate_bias(control.controlnet_down_blocks[0], unet.conv_out)
    configure_norm(unet.conv_norm_out)
    for net in (unet, control):
        for name, layer in net.named_modules():
            if name == "time_embedding.linear_2" or name.endswith(".time_emb_proj"):
                target = "_old_forward" if hasattr(layer, "_hf_hook") else "forward"
                setattr(layer, target, partial(project, layer, rows=8, columns=128))
        separate_bias(net.conv_in)
        down = net.down_blocks[0]
        configure_norm(down.attentions[0].norm)
        for i, block in enumerate(down.resnets):
            separate_bias(block.conv1, block.conv2)
            if net is control or i == 1:
                configure_norm(block.norm1, block.norm2)

    separate_bias(vae.quant_conv, vae.post_quant_conv)
    configure_norm(vae.encoder.mid_block.attentions[0].group_norm)
    for part in (vae.encoder, vae.decoder):
        separate_bias(part.conv_in, part.conv_out)
        configure_norm(part.conv_norm_out)
        for block in part.modules():
            if isinstance(block, ResnetBlock2D):
                configure_norm(block.norm1, block.norm2)
                separate_bias(block.conv1, block.conv2)
                if block.conv_shortcut is not None:
                    separate_bias(block.conv_shortcut)
    for block in vae.encoder.down_blocks[:3]:
        separate_bias(block.downsamplers[0].conv)
    for block in vae.decoder.up_blocks[:2]:
        separate_bias(block.upsamplers[0].conv)
