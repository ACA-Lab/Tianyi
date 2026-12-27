"""Generate 17-frame clips with the dense FastWan QAD transformer."""

import json
from pathlib import Path

import imageio
import torch
from diffusers import AutoencoderKLWan, WanTransformer3DModel
from fastvideo.models.schedulers.scheduling_flow_unipc_multistep import (
    FlowUniPCMultistepScheduler,
)
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file
from transformers import AutoTokenizer, UMT5EncoderModel

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_transformer(base, checkpoint):
    config = WanTransformer3DModel.load_config(base / "transformer")
    transformer = WanTransformer3DModel.from_config(config)
    transformer.load_state_dict(load_file(checkpoint), strict=True, assign=True)
    return transformer.eval().to("npu", torch.bfloat16)


def encode_prompt(prompt, tokenizer, encoder):
    tokens = tokenizer(
        prompt,
        max_length=512,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )
    length = int(tokens.attention_mask.sum())
    embeddings = encoder(
        input_ids=tokens.input_ids.to("npu"),
        attention_mask=tokens.attention_mask.to("npu"),
    ).last_hidden_state
    embeddings[:, length:] = 0
    return embeddings


def sample(transformer, embeddings, seed, settings):
    if settings["guidance_scale"] != 1:
        raise ValueError("The distilled QAD model uses guidance 1")
    shape = (
        1,
        16,
        (settings["num_frames"] - 1) // 4 + 1,
        settings["height"] // 8,
        settings["width"] // 8,
    )
    generator = torch.Generator().manual_seed(seed)
    latents = torch.randn(shape, dtype=embeddings.dtype, generator=generator)
    scheduler = FlowUniPCMultistepScheduler(shift=3.0)
    scheduler.set_timesteps(settings["num_inference_steps"], device="cpu")
    for timestep in scheduler.timesteps:
        inputs = scheduler.scale_model_input(latents, timestep)
        prediction = transformer(
            hidden_states=inputs.to("npu", torch.bfloat16),
            timestep=timestep.expand(1).to("npu"),
            encoder_hidden_states=embeddings.bfloat16(),
            return_dict=False,
        )[0]
        latents = scheduler.step(
            prediction.cpu(), timestep, latents, return_dict=False
        )[0]
    return latents


def decode(vae, latents):
    mean = latents.new_tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
    std = latents.new_tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
    with torch.autocast("npu", dtype=torch.bfloat16):
        video = vae.decode((latents * std + mean).to("npu"), return_dict=False)[0]
    frames = (video[0] / 2 + 0.5).clamp(0, 1).float()
    return (frames * 255).byte().permute(1, 2, 3, 0).cpu().numpy()


@torch.inference_mode()
def main():
    requests = read_requests(__doc__)
    config_path = (
        Path(__file__).resolve().parents[3] / "models/fastwan_qad_1_3b_sa2/config.json"
    )
    config = json.loads(config_path.read_text())
    settings = config["sampling"]
    use_fp32()
    torch.set_num_threads(4)
    base = Path(snapshot_download(**config["base"]))
    transformer = load_transformer(base, hf_hub_download(**config["checkpoint"]))
    tokenizer = AutoTokenizer.from_pretrained(base / "tokenizer")
    encoder = UMT5EncoderModel.from_pretrained(
        base / "text_encoder", torch_dtype=torch.float32
    ).to("npu")
    vae = AutoencoderKLWan.from_pretrained(base / "vae", torch_dtype=torch.float32).to(
        "npu"
    )
    for row in requests:
        embeddings = encode_prompt(row["prompt"], tokenizer, encoder)
        latents = sample(transformer, embeddings, row["seed"], settings)
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(
            str(output), decode(vae, latents), fps=settings["fps"], format="mp4"
        )


if __name__ == "__main__":
    main()
