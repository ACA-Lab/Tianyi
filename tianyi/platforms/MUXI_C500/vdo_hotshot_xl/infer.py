"""Generate eight-frame VDO Hotshot-XL clips on MetaX C500."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers import EulerAncestralDiscreteScheduler
from torch.nn import functional as F

from tianyi.models import hotshot_video
from tianyi.models.vdo_hotshot_xl import infer
from tianyi.platforms.MUXI_C500.scaled_linear import ScheduleAlphas


class HotshotEuler(EulerAncestralDiscreteScheduler):
    def set_timesteps(self, num_inference_steps, device=None):
        self.alphas_cumprod = self.alphas_cumprod.as_subclass(ScheduleAlphas)
        super().set_timesteps(num_inference_steps, device=device)


@torch.autocast("cuda", enabled=False)
def project_frames(layer, hidden_states, scale=1.0):
    # Hotshot folds the frames into the batch for the first spatial convolution.
    batch, channels, frames, height, width = hidden_states.shape
    images = hidden_states.transpose(1, 2).reshape(-1, channels, height, width)
    padded = F.pad(images.float(), (1, 1, 1, 1))
    weight = layer.weight.float()
    output = images.new_zeros(
        (batch * frames, layer.out_channels, height, width), dtype=torch.float32
    )
    # Accumulate the 3x3 products in channel order and round before adding bias.
    for channel in range(channels):
        for row in range(3):
            for col in range(3):
                patch = padded[
                    :, channel : channel + 1, row : row + height, col : col + width
                ]
                output.addcmul_(patch, weight[:, channel, row, col].view(1, -1, 1, 1))
    output = output.half().contiguous(memory_format=torch.channels_last)
    output = (output.float() + layer.bias.float()[None, :, None, None]).half()
    return output.unflatten(0, (batch, frames)).transpose(1, 2)


def normalize(layer, states):
    if states.dtype == torch.float16:
        return layer(states)
    return F.layer_norm(
        states,
        layer.normalized_shape,
        layer.weight.float(),
        layer.bias.float(),
        layer.eps,
    ).half()


@torch.autocast("cuda", enabled=False)
def clip_block(
    layer,
    round_output,
    hidden_states,
    attention_mask,
    causal_attention_mask,
    output_attentions=False,
):
    states = normalize(layer.layer_norm1, hidden_states)
    attention, weights = layer.self_attn(
        hidden_states=states.float(),
        attention_mask=attention_mask.float() if attention_mask is not None else None,
        causal_attention_mask=causal_attention_mask.float()
        if causal_attention_mask is not None
        else None,
        output_attentions=output_attentions,
    )
    residual = (hidden_states + attention).half()
    states = layer.layer_norm2(residual).float()
    first, second = layer.mlp.fc1, layer.mlp.fc2
    states = F.linear(states, first.weight.float(), first.bias.float())
    states = F.linear(F.gelu(states), second.weight.float(), second.bias.float())
    states = residual + states
    if round_output:
        states = states.half()
    return (states, weights) if output_attentions else (states,)


def load_pipeline(load, *args, **kwargs):
    pipe = load(*args, **kwargs)
    conv = pipe.unet.conv_in
    conv.forward = partial(project_frames, conv)
    layers = pipe.text_encoder_2.text_model.encoder.layers
    for index, layer in enumerate(layers):
        layer.self_attn.float()
        # CLIP exports the penultimate and final states in FP16.
        layer.forward = partial(clip_block, layer, index >= len(layers) - 2)
    return pipe


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    pipeline = hotshot_video.HotshotXLPipeline
    load = partial(load_pipeline, pipeline.from_pretrained)
    with (
        patch.object(pipeline, "from_pretrained", load),
        patch.object(hotshot_video, "EulerAncestralDiscreteScheduler", HotshotEuler),
    ):
        hotshot_video.generate(Path(infer.__file__).with_name("config.json"))
