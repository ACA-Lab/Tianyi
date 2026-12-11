"""The Nunchaku 0.3.1 FLUX forward path with the packed MLU blocks."""

import torch
from diffusers import FluxTransformer2DModel
from diffusers.models.modeling_outputs import Transformer2DModelOutput


def residual_fma(x, scale, bias):
    return torch.addcmul(bias.float(), x.float(), scale.float()).to(x.dtype)


class Nunchaku031Transformer(FluxTransformer2DModel):
    def forward(
        self,
        hidden_states,
        encoder_hidden_states=None,
        pooled_projections=None,
        timestep=None,
        img_ids=None,
        txt_ids=None,
        guidance=None,
        joint_attention_kwargs=None,
        controlnet_block_samples=None,
        controlnet_single_block_samples=None,
        return_dict=True,
    ):
        image = self.x_embedder(hidden_states)
        timestep = timestep.to(image.dtype) * 1000
        if guidance is None:
            conditioning = self.time_text_embed(timestep, pooled_projections)
        else:
            guidance = guidance.to(image.dtype) * 1000
            conditioning = self.time_text_embed(timestep, guidance, pooled_projections)
        text = self.context_embedder(encoder_hidden_states)
        if txt_ids.ndim == 3:
            txt_ids = txt_ids[0]
        if img_ids.ndim == 3:
            img_ids = img_ids[0]
        rotary = self.pos_embed(torch.cat((txt_ids, img_ids), dim=0))

        text, image = self.transformer_blocks[0](
            hidden_states=image,
            encoder_hidden_states=text,
            temb=conditioning,
            image_rotary_emb=rotary,
            joint_attention_kwargs=joint_attention_kwargs,
            controlnet_block_samples=controlnet_block_samples,
            controlnet_single_block_samples=controlnet_single_block_samples,
        )
        image = torch.cat([text, image], dim=1)[:, text.shape[1] :, ...]
        output = self.proj_out(self.norm_out(image, conditioning))
        return Transformer2DModelOutput(sample=output) if return_dict else (output,)
