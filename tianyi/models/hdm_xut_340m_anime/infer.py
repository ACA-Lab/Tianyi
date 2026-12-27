"""Generate images with the native HDM XUT pipeline."""

import json
from pathlib import Path

import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import Qwen2Tokenizer, Qwen3Config, Qwen3ForCausalLM
from transformers.modeling_outputs import BaseModelOutputWithPast

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.text_to_image import run_cli


def load_state(model, source):
    model.half().eval()
    model.load_state_dict(load_file(source), strict=True)
    return model


def support_empty_conditioning(encoder):
    original = encoder.forward

    def forward(input_ids, **kwargs):
        # The empty negative prompt has no tokens. Preserve that sequence length.
        if input_ids.shape[1] == 0:
            hidden = encoder.embed_tokens.weight.new_empty(
                (input_ids.shape[0], 0, encoder.config.hidden_size)
            )
            return BaseModelOutputWithPast(last_hidden_state=hidden)
        return original(input_ids=input_ids, **kwargs)

    encoder.forward = forward


def load_pipeline(config, *, device="cuda"):
    import xut.env

    xut.env.TORCH_COMPILE = False
    from hdm import XUDiTConditionModel
    from hdm.pipeline import HDMXUTPipeline

    root = Path(snapshot_download(**config["checkpoint"]))
    architecture = json.loads((root / "transformer/config.json").read_text())
    transformer = load_state(
        XUDiTConditionModel(
            **{
                key: value
                for key, value in architecture.items()
                if not key.startswith("_")
            }
        ),
        root / "transformer/diffusion_pytorch_model.safetensors",
    )
    text = load_state(
        Qwen3ForCausalLM(Qwen3Config.from_json_file(root / "text_encoder/config.json")),
        root / "text_encoder/model.safetensors",
    )
    support_empty_conditioning(text.model)
    vae = load_state(
        Float32Decoder.from_config(root / "vae/config.json"),
        root / "vae/diffusion_pytorch_model.safetensors",
    ).float()
    vae.register_to_config(force_upcast=False)
    tokenizer = Qwen2Tokenizer.from_pretrained(
        root / "tokenizer", local_files_only=True
    )
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        root / "scheduler", local_files_only=True
    )
    return HDMXUTPipeline(transformer, text.model, tokenizer, vae, scheduler).to(device)


def generate(pipe, prompt, *, seed, negative_prompt, guidance_scale, **sampling):
    return pipe(
        prompts=prompt,
        negative_prompts=negative_prompt,
        cfg_scale=guidance_scale,
        generator=torch.Generator("cpu").manual_seed(seed),
        **sampling,
    ).images[0]


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
