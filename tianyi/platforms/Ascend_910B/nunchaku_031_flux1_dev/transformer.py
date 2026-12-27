"""Load the Nunchaku 0.3.1 FLUX checkpoint without the CUDA extension."""

import json
from pathlib import Path

import torch
from diffusers import FluxTransformer2DModel
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from safetensors import safe_open
from safetensors.torch import load_file

from tianyi.models.nunchaku_031_flux1_dev.blocks import FluxBlocks

from . import ops


def rotary(ids):
    # Nunchaku computes angles in FP64 and stores each sine before its cosine.
    parts = []
    for positions, dim in zip(ids.cpu().double().reshape(-1, 3).T, (16, 56, 56)):
        theta = 10000 ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim)
        angles = positions[:, None] * theta.reciprocal()
        parts.append(torch.stack([angles.sin(), angles.cos()], dim=-1))
    return torch.cat(parts, dim=1).view(1, -1, 64, 1, 2).float().to(ids.device)


class QuantizedFluxTransformer(FluxTransformer2DModel):
    def forward(
        self,
        hidden_states,
        encoder_hidden_states,
        pooled_projections,
        timestep,
        img_ids,
        txt_ids,
        guidance,
        joint_attention_kwargs=None,
        return_dict=True,
    ):
        if joint_attention_kwargs:
            raise ValueError("Nunchaku FLUX does not support extra attention arguments")
        image = self.x_embedder(hidden_states)
        temb = self.time_text_embed(
            timestep.to(image.dtype) * 1000,
            guidance.to(image.dtype) * 1000,
            pooled_projections,
        )
        text = self.context_embedder(encoder_hidden_states)
        img_rope, txt_rope = rotary(img_ids), rotary(txt_ids)
        joint = self.blocks(
            image,
            text,
            temb,
            img_rope,
            txt_rope,
            torch.cat([txt_rope, img_rope], dim=1),
        )
        sample = self.proj_out(self.norm_out(joint[:, text.size(1) :], temb))
        return Transformer2DModelOutput(sample=sample) if return_dict else (sample,)


def load_transformer(source, *, device, torch_dtype, block_ops=ops):
    root = Path(source)
    if root.is_file():
        with safe_open(root, framework="pt") as checkpoint:
            config = json.loads(checkpoint.metadata()["config"])
    else:
        config = QuantizedFluxTransformer.load_config(root)
    model = QuantizedFluxTransformer.from_config(
        dict(config, num_layers=0, num_single_layers=0)
    )
    model.register_to_config(
        num_layers=config["num_layers"], num_single_layers=config["num_single_layers"]
    )
    # Fill and Kontext pack the dense layers and the INT4 blocks into one file.
    if root.is_file():
        state = load_file(root)
        dense = {name: state.pop(name) for name in model.state_dict()}
    else:
        dense = load_file(root / "unquantized_layers.safetensors")
        state = load_file(root / "transformer_blocks.safetensors")
    model.load_state_dict(dense, assign=True)
    model.to(device=device, dtype=torch_dtype)
    model.blocks = FluxBlocks(state, device, block_ops)
    return model.eval()
