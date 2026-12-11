"""Generate images with TencentARC's native Flux-Mini transformer."""

import sys
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import torch
from diffusers import FlowMatchEulerDiscreteScheduler, FluxPipeline
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from torch import nn
from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


class FluxMiniAdapter(nn.Module):
    """Translate the Diffusers pipeline inputs to the author’s Flux call."""

    def __init__(self, core):
        super().__init__()
        self.core = core
        self.config = SimpleNamespace(in_channels=64, guidance_embeds=True)

    @property
    def dtype(self):
        return next(self.core.parameters()).dtype

    def cache_context(self, *_args, **_kwargs):
        return nullcontext()

    def forward(
        self,
        hidden_states,
        timestep,
        guidance,
        pooled_projections,
        encoder_hidden_states,
        txt_ids,
        img_ids,
        joint_attention_kwargs=None,
        return_dict=False,
    ):
        if return_dict:
            raise ValueError("FluxMiniAdapter supports the pipeline tuple contract")
        if (
            joint_attention_kwargs
            and joint_attention_kwargs.get("ip_adapter_image_embeds") is not None
        ):
            raise ValueError(
                "IP Adapter input is outside the official flux-mini contract"
            )
        dtype = self.dtype
        if txt_ids.ndim == 2:
            txt_ids = txt_ids.unsqueeze(0).expand(hidden_states.shape[0], -1, -1)
        if img_ids.ndim == 2:
            img_ids = img_ids.unsqueeze(0).expand(hidden_states.shape[0], -1, -1)
        prediction = self.core(
            img=hidden_states.to(dtype),
            img_ids=img_ids,
            txt=encoder_hidden_states.to(dtype),
            txt_ids=txt_ids,
            timesteps=timestep.to(dtype),
            y=pooled_projections.to(dtype),
            guidance=guidance.to(dtype) if guidance is not None else None,
        )
        return (prediction,)


def load_pipeline(config, device="cuda"):
    checkpoint = Path(snapshot_download(**config["checkpoint"]))
    base = download_files(**config["base"])
    # The architecture distributed with the checkpoint imports its sibling layers.py.
    sys.path.insert(0, str(checkpoint))
    architecture = import_module("model")
    core = architecture.Flux(architecture.FluxParams(**config["architecture"]))
    core.load_state_dict(
        load_file(str(checkpoint / "flux-mini.safetensors")), strict=True
    )
    core.to(device=device, dtype=torch.bfloat16).eval()

    options = {"torch_dtype": torch.bfloat16, "local_files_only": True}
    pipe = FluxPipeline(
        scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(
            base, subfolder="scheduler"
        ),
        vae=Float32Decoder.from_pretrained(base, subfolder="vae", **options).float(),
        text_encoder=CLIPTextModel.from_pretrained(
            base, subfolder="text_encoder", **options
        ),
        tokenizer=CLIPTokenizer.from_pretrained(base, subfolder="tokenizer"),
        text_encoder_2=T5EncoderModel.from_pretrained(
            base, subfolder="text_encoder_2", **options
        ),
        tokenizer_2=T5TokenizerFast.from_pretrained(base, subfolder="tokenizer_2"),
        transformer=FluxMiniAdapter(core),
    )
    return pipe.to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
