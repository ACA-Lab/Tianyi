"""Generate pixel art with PixelArtRedmond on MetaX C500."""

from pathlib import Path

import torch
from torch.nn import functional as F

from tianyi.models.pixelart_redmond import infer
from tianyi.platforms.MUXI_C500._sdxl_projections import load_lora_pipeline


class PixelArtAttention:
    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        temb=None,
    ):
        source = (
            hidden_states if encoder_hidden_states is None else encoder_hidden_states
        )
        query = attn.head_to_batch_dim(attn.to_q(hidden_states))
        key = attn.head_to_batch_dim(attn.to_k(source))
        value = attn.head_to_batch_dim(attn.to_v(source))
        weights = attn.get_attention_scores(query, key, None)
        # Align each value head for the C500 batched matrix product.
        output = torch.bmm(weights, F.pad(value, (0, 32)))
        output = attn.batch_to_head_dim(output[:, :, : value.size(2)].contiguous())
        return attn.to_out[1](attn.to_out[0](output))


def load_pipeline(config):
    pipe = load_lora_pipeline(config, infer.load_pipeline)
    pipe.unet.set_attn_processor(PixelArtAttention())
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
