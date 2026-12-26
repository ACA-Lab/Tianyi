"""Generate images with the SD3.5 Large Photorealistic LoRA on MetaX C500."""

from pathlib import Path

import torch
from diffusers import StableDiffusion3Pipeline
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import generate_image, run_cli

CONFIG = Path(__file__).parents[3] / "models/sd35_large_photorealistic_lora/config.json"

PROJECTIONS = {
    "x_block_attn_qkv": ("attn.to_q", "attn.to_k", "attn.to_v"),
    "context_block_attn_qkv": ("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"),
    "x_block_attn_proj": ("attn.to_out.0",),
    "context_block_attn_proj": ("attn.to_add_out",),
    "x_block_mlp_fc1": ("ff.net.0.proj",),
    "x_block_mlp_fc2": ("ff.net.2",),
    "context_block_mlp_fc1": ("ff_context.net.0.proj",),
    "context_block_mlp_fc2": ("ff_context.net.2",),
    "x_block_adaLN_modulation_1": ("norm1.linear",),
    "context_block_adaLN_modulation_1": ("norm1_context.linear",),
}


def load_adapter(transformer, path):
    weights = load_file(path)
    state = {}
    alphas = {}
    for key, alpha in weights.items():
        if not key.endswith(".alpha"):
            continue
        group = key.removesuffix(".alpha")
        block, layer = group.removeprefix("lora_unet_joint_blocks_").split("_", 1)
        down = weights[f"{group}.lora_down.weight"]
        up = weights[f"{group}.lora_up.weight"]
        targets = PROJECTIONS[layer]
        if (
            layer == "context_block_adaLN_modulation_1"
            and int(block) == len(transformer.transformer_blocks) - 1
        ):
            # The final context block emits shift then scale in the original SD3 model.
            shift, scale = up.chunk(2)
            up = torch.cat((scale, shift))
        for target, rows in zip(targets, up.chunk(len(targets)), strict=True):
            name = f"transformer.transformer_blocks.{block}.{target}"
            state[f"{name}.lora_A.weight"] = down
            state[f"{name}.lora_B.weight"] = rows
            alphas[f"{name}.alpha"] = alpha.item()
    transformer.load_lora_adapter(state, network_alphas=alphas)


def load_pipeline(config):
    pipeline = StableDiffusion3Pipeline.from_pretrained(
        download_files(**config["base"]),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    load_adapter(pipeline.transformer, hf_hub_download(**config["adapter"]))
    pipeline.fuse_lora(components=["transformer"], lora_scale=1.0)
    return pipeline.to("cuda:0")


def generate(pipe, prompt, **sampling):
    sampling.update(
        width=960,
        height=1280,
        num_inference_steps=24,
        guidance_scale=4.0,
        negative_prompt="(lowres, low quality, worst quality)",
    )
    return generate_image(pipe, prompt, **sampling)


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__, generate=generate)
