"""Generate video with Krea's causal Wan modular pipeline."""

import json
from pathlib import Path

import torch
from diffusers import ModularPipeline
from diffusers.modular_pipelines import PipelineState
from diffusers.utils import export_to_video
from huggingface_hub import snapshot_download
from torch.nn.attention.flex_attention import flex_attention
from transformer import causal_model

from tianyi.models.video_diffusion import read_requests

BLOCKS = Path("/opt/tianyi/krea_modular")


def load_model(config, device="cuda"):
    transformer_dir = Path(snapshot_download(**config["transformer"])) / "transformer"
    base = snapshot_download(**config["conditioning"])
    pipe = ModularPipeline.from_pretrained(
        str(BLOCKS), trust_remote_code=True, local_files_only=True
    )
    components = ["scheduler", "text_encoder", "tokenizer", "vae"]
    for name in components:
        pipe._component_specs[name].pretrained_model_name_or_path = base
    pipe.load_components(
        names=components,
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype={"default": torch.bfloat16, "vae": torch.float16},
    )
    if torch.device(device).type == "cuda":
        causal_model.flex_attention = torch.compile(
            flex_attention, dynamic=False, mode="default"
        )
    transformer = causal_model.CausalWanModel.from_pretrained(
        transformer_dir, torch_dtype=torch.bfloat16
    )
    pipe.register_components(transformer=transformer)
    for block in transformer.blocks:
        block.self_attn.fuse_projections()
    pipe.text_encoder.to(device)
    pipe.vae.to(device)
    transformer.enable_group_offload(
        onload_device=torch.device(device),
        offload_device=torch.device("cpu"),
        offload_type="block_level",
        num_blocks_per_group=4,
        use_stream=False,
    )
    return pipe


@torch.no_grad()
def generate(pipe, prompt, seed, config):
    state = PipelineState()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    frames = []
    for index in range(config["num_blocks"]):
        state = pipe(
            state,
            prompt=[prompt],
            num_inference_steps=config["num_inference_steps"],
            num_blocks=config["num_blocks"],
            block_idx=index,
            generator=generator,
        )
        frames.extend(state.values["videos"][0])
    return frames


def main(load=load_model):
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    pipe = load(config)
    for row in requests:
        frames = generate(pipe, row["prompt"], row["seed"], config)
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        export_to_video(frames, str(output), fps=config["fps"])


if __name__ == "__main__":
    main()
